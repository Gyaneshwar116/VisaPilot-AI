"""Shared constants for countries, visa categories, and metadata keys."""

# --- SUPPORTED COUNTRIES & UI OPTIONS ---
COUNTRIES = {
    "usa": {
        "display_name": "USA",
        "authority": "U.S. Department of State / USCIS",
        "portal": "https://travel.state.gov",
        "visas": {
            "all": "All USA Visas",
            "student": "Student (F-1)",
            "visitor": "Visitor (B-1/B-2)",
        },
    },
    "uk": {
        "display_name": "UK",
        "authority": "UK Visas and Immigration (UKVI)",
        "portal": "https://www.gov.uk/browse/visas-immigration",
        "visas": {
            "all": "All UK Visas",
            "student": "Student Visa",
            "visitor": "Standard Visitor",
        },
    },
    "australia": {
        "display_name": "Australia",
        "authority": "Australian Department of Home Affairs",
        "portal": "https://immi.homeaffairs.gov.au",
        "visas": {
            "all": "All Australia Visas",
            "student": "Student (Subclass 500)",
            "visitor": "Visitor (Subclass 600)",
        },
    },
}


# --- VISA CATEGORIES ---
VISA_CATEGORY_ALL = "all"
VISA_CATEGORY_STUDENT = "student"
VISA_CATEGORY_VISITOR = "visitor"
VISA_CATEGORY_GENERAL = "general"


# --- FILENAME HINTS (Used by doc_loader.py to auto-tag PDFs) ---
CATEGORY_HINTS = {
    VISA_CATEGORY_STUDENT: (
        "student",
        "f-1",
        "f1",
        "402.5",
        "500",
        "study",
        "sevp",
        "106",
    ),
    VISA_CATEGORY_VISITOR: (
        "visitor",
        "visit",
        "b-1",
        "b1",
        "b-2",
        "b2",
        "402.2",
        "600",
        "tourist",
    ),
}


# --- QDRANT METADATA PAYLOAD KEYS ---
META_COUNTRY = "country"
META_VISA_CATEGORY = "visa_category"
META_AUTHORITY = "authority"
META_SOURCE_FILE = "source_file"
META_PAGE_NUMBER = "page_number"
META_CHUNK_INDEX = "chunk_index"

# Fields indexed in Qdrant for fast filtering before search
QDRANT_INDEX_FIELDS = [
    META_COUNTRY,
    META_VISA_CATEGORY,
    META_SOURCE_FILE,
]


if __name__ == "__main__":
    print("Constants OK! Supported countries:", list(COUNTRIES.keys()))