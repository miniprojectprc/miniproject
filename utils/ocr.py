"""
utils/ocr.py — DEPRECATED

The OCR functionality is handled directly in app.py with a cached
EasyOCR reader (lazy-loaded on first image upload).

This file previously created a NEW reader on every call (slow).
Use app.py's get_ocr_reader() instead.
"""

# This file is intentionally empty.
# See app.py get_ocr_reader() for the correct implementation.
