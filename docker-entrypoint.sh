#!/bin/sh
# Seed the sample handbook when the Chroma index is missing, then start
# whatever the image was asked to run (Streamlit on the Space).
set -eu
python scripts/seed_knowledge_base.py
exec "$@"
