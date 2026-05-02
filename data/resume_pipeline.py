"""
Resume extraction pipeline — powered by NVIDIA NIM (free tier).

What this does:
  1. Queries both MongoDB collections (skills_survey + dbms_survey) for
     response docs that have a resume_url but haven't been extracted yet.
  2. Downloads each resume from the Supabase public URL.
  3. Extracts text (PDF via PyMuPDF, DOCX via python-docx).
  4. Sends text to a NIM-hosted LLM with guided_json — output is
     guaranteed valid JSON, no parsing retries needed.
  5. Writes result to resume_extractions.extractions in Cluster0,
     linked to the original response via source_response_id.

Run:
  python resume_pipeline.py                  # process all pending
  python resume_pipeline.py --dry-run        # print without writing
  python resume_pipeline.py --limit 3        # test on 3 resumes
  python resume_pipeline.py --model <name>   # override model

.env keys needed (same file as your existing backend):
  MONGO_URI
  NVIDIA_API_KEY        (nvapi-... key from build.nvidia.com)

pip install:
  pymongo pymupdf python-docx openai certifi python-dotenv requests
"""

import argparse
import io
import json
import os
import sys
import time
import datetime

import certifi
import fitz  # PyMuPDF
import requests
from docx import Document as DocxDocument
from dotenv import load_dotenv
from openai import OpenAI
from pymongo import MongoClient

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

MONGO_URI    = os.getenv("MONGO_URI")
NVIDIA_KEY   = os.getenv("NVIDIA_API_KEY")
NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"

# Best free model for structured extraction. Alternatives:
#   mistralai/mixtral-8x22b-instruct-v0.1
#   nvidia/llama-3.1-nemotron-70b-instruct
DEFAULT_MODEL    = "meta/llama-3.3-70b-instruct"
MAX_RESUME_CHARS = 12_000
RATE_LIMIT_PAUSE = 1.5      # 40 req/min limit on free tier

# ── MongoDB ───────────────────────────────────────────────────────────────────

mongo           = MongoClient(MONGO_URI, tlsCAFile=certifi.where())
ai_responses    = mongo["skills_survey"]["responses"]
dbms_responses  = mongo["dbms_survey"]["responses"]
extractions_col = mongo["resume_extractions"]["extractions"]

# ── JSON schema ───────────────────────────────────────────────────────────────
# Passed as guided_json to NIM — the model is constrained to emit valid JSON
# matching this schema exactly. No code fences, no preamble, no parse errors.

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "person_type": {
            "type": "string",
            "enum": ["professional", "student"],
            "description": (
                "professional = has 1+ real industry jobs beyond internships. "
                "student = primarily academic, may have internships but no full career yet."
            )
        },
        "current_role": {
            "type": "object",
            "properties": {
                "title":        {"type": ["string", "null"]},
                "company":      {"type": ["string", "null"]},
                "company_type": {
                    "type": ["string", "null"],
                    "enum": [
                        "Big Tech", "Startup", "Mid-size Tech", "Consulting",
                        "Finance/Quant", "Healthcare/Biotech", "Government/National Lab",
                        "University/Research", "Cloud Platform", "Data Platform", "Other", None
                    ]
                }
            }
        },
        "education": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "degree":          {"type": "string"},
                    "major":           {"type": "string"},
                    "institution":     {"type": "string"},
                    "graduation_year": {"type": ["integer", "null"]},
                    "gpa":             {"type": ["string", "null"]}
                },
                "required": ["degree", "major", "institution"]
            }
        },
        "career_stages": {
            "type": "array",
            "description": "One entry per job/internship, ordered oldest first.",
            "items": {
                "type": "object",
                "properties": {
                    "stage_number":        {"type": "integer"},
                    "role_title":          {"type": "string"},
                    "company":             {"type": ["string", "null"]},
                    "company_type":        {"type": ["string", "null"]},
                    "duration_months":     {"type": ["integer", "null"]},
                    "start_year":          {"type": ["integer", "null"]},
                    "end_year":            {"type": ["integer", "null"]},
                    "skills_demonstrated": {"type": "array", "items": {"type": "string"}},
                    "project_types":       {"type": "array", "items": {"type": "string"}}
                },
                "required": ["stage_number", "role_title"]
            }
        },
        "all_skills_mentioned": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Every technical skill, tool, language, framework in the resume. Be thorough."
        },
        "skill_progression": {
            "type": ["object", "null"],
            "description": "Only for professionals with 2+ jobs. Null for students.",
            "properties": {
                "foundation_skills":       {"type": "array", "items": {"type": "string"}},
                "skills_added_mid_career": {"type": "array", "items": {"type": "string"}},
                "skills_at_current_role":  {"type": "array", "items": {"type": "string"}}
            }
        },
        "projects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name":        {"type": ["string", "null"]},
                    "description": {"type": "string"},
                    "tech_stack":  {"type": "array", "items": {"type": "string"}},
                    "complexity":  {
                        "type": "integer",
                        "enum": [1, 2, 3],
                        "description": "1=coursework, 2=independent project, 3=production/research"
                    }
                },
                "required": ["description", "tech_stack", "complexity"]
            }
        },
        "certifications": {"type": "array", "items": {"type": "string"}},
        "publications":   {
            "type": "integer",
            "description": "Count of publications or preprints. 0 if none."
        },
        "target_domain": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Career domains this person is oriented toward."
        },
        "inferred_career_track": {
            "type": ["string", "null"],
            "description": (
                "The single clearest career track, e.g. 'Data Engineer', 'ML Engineer', "
                "'Software Engineer -> ML'. For students: what are they preparing for?"
            )
        },
        "key_inflection_points": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "For professionals: moments where trajectory meaningfully changed. "
                "Empty array for students."
            )
        },
        "survey_calibration": {
            "type": "object",
            "properties": {
                "strong_skills": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Skills with clear evidence in the resume."
                },
                "likely_overrated_domains": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Domains with little concrete evidence — possibly overrated."
                },
                "skill_gaps_visible": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Skills common for their apparent target role that are absent."
                }
            },
            "required": ["strong_skills", "likely_overrated_domains", "skill_gaps_visible"]
        },
        "resume_quality_signals": {
            "type": "object",
            "properties": {
                "has_quantified_impact":        {"type": "boolean"},
                "has_github_or_portfolio":      {"type": "boolean"},
                "has_publications_or_research": {"type": "boolean"},
                "overall_experience_level": {
                    "type": "string",
                    "enum": ["student", "entry", "mid", "senior"]
                }
            },
            "required": [
                "has_quantified_impact", "has_github_or_portfolio",
                "has_publications_or_research", "overall_experience_level"
            ]
        }
    },
    "required": [
        "person_type", "education", "career_stages", "all_skills_mentioned",
        "projects", "certifications", "publications", "target_domain",
        "inferred_career_track", "key_inflection_points",
        "survey_calibration", "resume_quality_signals"
    ]
}

SYSTEM_PROMPT = (
    "You are a resume parser that outputs ONLY raw JSON with no explanation, "
    "no markdown, no code fences. You must fill in the exact JSON template provided. "
    "Never add, rename, or remove keys. Never change value types. "
    "person_type must be exactly 'professional' or 'student'. "
    "overall_experience_level must be exactly one of: student, entry, mid, senior."
)

# Template shown to the model — it fills in the values, never changes the keys or types.
# This is more reliable than describing a schema when guided_json is not enforced.
EXTRACTION_TEMPLATE = '''Fill in this exact JSON template using information from the resume.
Do not add keys. Do not rename keys. Do not change value types.
Return only the filled JSON object, nothing else.

{
  "person_type": "professional or student",
  "current_role": {
    "title": "job title or null",
    "company": "company name or null",
    "company_type": "one of: Big Tech, Startup, Mid-size Tech, Consulting, Finance/Quant, Healthcare/Biotech, Government/National Lab, University/Research, Cloud Platform, Data Platform, Other, or null"
  },
  "education": [
    {
      "degree": "BS/MS/PhD/etc",
      "major": "field of study",
      "institution": "school name",
      "graduation_year": 2024,
      "gpa": "3.8/4.0 or null"
    }
  ],
  "career_stages": [
    {
      "stage_number": 1,
      "role_title": "job title",
      "company": "company name or null",
      "company_type": "same enum as above or null",
      "duration_months": 6,
      "start_year": 2021,
      "end_year": 2022,
      "skills_demonstrated": ["exact tool or technology names from bullet points, e.g. Python, PostgreSQL, Airflow"],
      "project_types": ["ETL pipeline", "dashboard"]
    }
  ],
  "all_skills_mentioned": ["every", "technical", "skill", "tool", "language", "framework", "from", "resume"],
  "skill_progression": {
    "foundation_skills": ["skills from earliest roles"],
    "skills_added_mid_career": ["skills added later"],
    "skills_at_current_role": ["skills at most recent role"]
  },
  "projects": [
    {
      "name": "project name or null",
      "description": "one sentence description",
      "tech_stack": ["tech1", "tech2"],
      "complexity": 2
    }
  ],
  "certifications": ["cert1", "cert2"],
  "publications": 0,
  "target_domain": ["Data Engineering", "ML Engineering"],
  "inferred_career_track": "single clearest career track",
  "key_inflection_points": ["moment career changed direction"],
  "survey_calibration": {
    "strong_skills": ["skills with concrete project or work evidence"],
    "likely_overrated_domains": ["domains claimed but little evidence"],
    "skill_gaps_visible": ["skills missing for their apparent target role"]
  },
  "resume_quality_signals": {
    "has_quantified_impact": false,
    "has_github_or_portfolio": false,
    "has_publications_or_research": false,
    "overall_experience_level": "student or entry or mid or senior"
  }
}

Rules:
- person_type: use "professional" if they have 1+ real industry jobs (not just internships), else "student"
- career_stages: order oldest first, stage_number starts at 1
- skills_demonstrated: extract the EXACT tool/technology names from that role's bullet points (e.g. "PostgreSQL" not "databases", "Apache Kafka" not "streaming"). Never summarize — copy the actual names.
- end_year: null ONLY if this is their current active role. If a later role exists in the resume, infer end_year from the next role's start_year or from dates listed.
- skill_progression: set to null if student with fewer than 2 jobs
- all_skills_mentioned: be thorough, include everything technical
- graduation_year and duration_months: use integers, null if unknown
- complexity: 1=coursework level, 2=independent project, 3=production or research grade
- publications: integer count, 0 if none

Resume:
'''

VISION_MODEL = "nvidia/llama-3.2-11b-vision-instruct"


def pdf_pages_to_images(file_bytes: bytes) -> list[bytes]:
    """Convert each PDF page to a PNG image bytes object."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    images = []
    for page in doc:
        # 2x zoom for better OCR quality
        mat = fitz.Matrix(2, 2)
        pix = page.get_pixmap(matrix=mat)
        images.append(pix.tobytes("png"))
    return images


def extract_text_with_vision(file_bytes: bytes, client: OpenAI) -> str:
    """
    For scanned/image PDFs: convert pages to images and use
    nvidia/llama-3.2-11b-vision-instruct to read the text.
    Returns concatenated text from all pages.
    """
    import base64
    pages = pdf_pages_to_images(file_bytes)
    all_text = []

    for i, img_bytes in enumerate(pages):
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        try:
            response = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"}
                            },
                            {
                                "type": "text",
                                "text": (
                                    "This is a page from a resume. "
                                    "Extract all the text exactly as it appears, "
                                    "preserving names, dates, company names, job titles, "
                                    "skills, and bullet points. "
                                    "Output only the extracted text, nothing else."
                                )
                            }
                        ]
                    }
                ],
                max_tokens=2000,
                temperature=0.0,
            )
            page_text = response.choices[0].message.content.strip()
            all_text.append(f"--- Page {i+1} ---\n{page_text}")
            time.sleep(RATE_LIMIT_PAUSE)
        except Exception as e:
            print(f"    Vision extraction failed for page {i+1}: {e}")

    return "\n\n".join(all_text)


# ── Text extraction ───────────────────────────────────────────────────────────

def fix_supabase_url(url: str) -> str:
    # Some early submissions were stored without /public/ in the path.
    # Correct: .../object/public/resumes/...
    # Broken:  .../object/resumes/...
    if "/object/resumes/" in url and "/object/public/resumes/" not in url:
        return url.replace("/object/resumes/", "/object/public/resumes/")
    return url


def extract_text_from_pdf(file_bytes: bytes) -> str:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    return "\n".join(page.get_text() for page in doc).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    docx = DocxDocument(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in docx.paragraphs if p.text.strip()).strip()


def extract_text(file_bytes: bytes, url: str) -> str:
    # Original filename is preserved after the UUID prefix in the Supabase path,
    # so extension detection from URL is reliable.
    url_path = url.lower().split("?")[0]
    if url_path.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    elif url_path.endswith(".doc"):
        try:
            return extract_text_from_docx(file_bytes)
        except Exception:
            return ""
    else:
        # Default to PDF; fallback to DOCX if PDF parse fails
        try:
            return extract_text_from_pdf(file_bytes)
        except Exception:
            try:
                return extract_text_from_docx(file_bytes)
            except Exception:
                return ""


# ── NIM call ──────────────────────────────────────────────────────────────────

def extract_with_nim(resume_text: str, client: OpenAI, model: str) -> dict:
    text = resume_text[:MAX_RESUME_CHARS]
    if len(resume_text) > MAX_RESUME_CHARS:
        text += "\n[truncated]"

    for attempt in range(2):
        try:
            kwargs = dict(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": EXTRACTION_TEMPLATE + text}
                ],
                temperature=0.1,
                max_tokens=2500,
            )
            if attempt == 0:
                kwargs["extra_body"] = {"nvext": {"guided_json": EXTRACTION_SCHEMA}}

            response = client.chat.completions.create(**kwargs)
            raw = response.choices[0].message.content.strip()

            if not raw:
                print(f"    Empty response on attempt {attempt + 1}, retrying without guided_json...")
                continue

            if raw.startswith("```"):
                raw = raw.split("```")[1].lstrip("json").strip()

            return json.loads(raw)

        except json.JSONDecodeError as e:
            print(f"    JSON parse error on attempt {attempt + 1}: {e}")
            print(f"    Raw output: {raw[:300]}")
            if attempt == 1:
                raise
        except Exception as e:
            print(f"    Error on attempt {attempt + 1}: {e}")
            if attempt == 1:
                raise

    raise ValueError("Both extraction attempts failed")


# ── Pipeline ──────────────────────────────────────────────────────────────────

def get_pending(limit: int | None) -> list[dict]:
    already_done = {
        str(d["source_response_id"])
        for d in extractions_col.find({}, {"source_response_id": 1})
    }
    results = []
    for col, form_type in [(ai_responses, "ai"), (dbms_responses, "dbms")]:
        for doc in col.find():
            # Filter in Python — MongoDB $exists queries miss these docs
            # likely due to an index issue on the collection
            url = doc.get("resume_url")
            if not url or not isinstance(url, str) or not url.startswith("http"):
                continue
            if str(doc["_id"]) in already_done:
                continue
            doc["_form_type"] = form_type
            results.append(doc)
            if limit and len(results) >= limit:
                return results
    return results[:limit] if limit else results


def process_one(doc: dict, nim: OpenAI, model: str, dry_run: bool) -> bool:
    form_type  = doc["_form_type"]
    resume_url = fix_supabase_url(doc["resume_url"])
    doc_id     = doc["_id"]

    print(f"\n  [{form_type.upper()}] _id={doc_id}")
    print(f"  URL: {resume_url}")

    try:
        r = requests.get(resume_url, timeout=30)
        r.raise_for_status()
    except Exception as e:
        print(f"  Download failed: {e}")
        return False

    text = extract_text(r.content, resume_url)
    if not text.strip():
        # No text layer — try vision model for scanned/image PDFs
        print("  No text layer found — attempting vision extraction...")
        try:
            text = extract_text_with_vision(r.content, nim)
        except Exception as e:
            print(f"  Vision extraction failed: {e}")

    if not text.strip():
        print("  Could not extract text by any method — skipping")
        if not dry_run:
            extractions_col.insert_one({
                "source_response_id": doc_id,
                "form_type":          form_type,
                "resume_url":         resume_url,
                "model":              model,
                "extracted":          None,
                "error":              "text_extraction_failed",
                "processed_at":       datetime.datetime.utcnow().isoformat(),
            })
        return False
    print(f"  Parsed {len(text)} chars")

    try:
        extracted = extract_with_nim(text, nim, model)
    except Exception as e:
        print(f"  Extraction failed: {e}")
        return False

    print(
        f"  person_type={extracted.get('person_type')} | "
        f"track={extracted.get('inferred_career_track')} | "
        f"skills={len(extracted.get('all_skills_mentioned', []))}"
    )

    if dry_run:
        print("  [DRY RUN] result:")
        print(json.dumps(extracted, indent=2)[:1200])
        return True

    extractions_col.insert_one({
        "source_response_id": doc_id,
        "form_type":          form_type,
        "resume_url":         resume_url,
        "model":              model,
        "extracted":          extracted,
        "processed_at":       datetime.datetime.utcnow().isoformat(),
    })
    print("  Saved to resume_extractions.extractions")
    return True


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print extractions without writing to MongoDB")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N resumes")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="NIM model string (default: meta/llama-3.3-70b-instruct)")
    args = parser.parse_args()

    if not MONGO_URI:
        sys.exit("MONGO_URI not set in .env")
    if not NVIDIA_KEY:
        sys.exit("NVIDIA_API_KEY not set — get one free at build.nvidia.com")

    nim = OpenAI(base_url=NIM_BASE_URL, api_key=NVIDIA_KEY)

    print(f"Model : {args.model}")
    pending = get_pending(args.limit)
    print(f"Found : {len(pending)} resumes to process")

    ok, fail = 0, 0
    for i, doc in enumerate(pending, 1):
        print(f"\n[{i}/{len(pending)}]")
        if process_one(doc, nim, args.model, args.dry_run):
            ok += 1
        else:
            fail += 1
        if i < len(pending):
            time.sleep(RATE_LIMIT_PAUSE)

    print(f"\nDone — success: {ok} | failed: {fail}")


if __name__ == "__main__":
    main()
