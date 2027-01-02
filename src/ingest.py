from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders.parsers.pdf import PyPDFParser
from langchain_core.documents.base import Blob
from langchain_text_splitters import RecursiveCharacterTextSplitter
import io
import os

from src.hybrid_retriever import assign_chunk_ids
from src.table_ingest import extract_table_aware_chunks, table_aware_enabled


def load_and_split_pdf(file_source, table_aware=None):
    """
    Load a PDF and split it into chunks.

    Args:
        file_source: either a file path string (for test scripts)
                     or a Streamlit UploadedFile object (for the app)
        table_aware: keep detected tables intact and tag them with table and
                     row metadata. None follows the TABLE_AWARE environment
                     variable, which is off by default.

    Returns:
        list of Document objects, each with page_content and metadata
    """

    if table_aware is None:
        table_aware = table_aware_enabled()

    if hasattr(file_source, "read"):
        # Uploads are parsed in memory.
        upload_name = getattr(file_source, "name", None) or "upload.pdf"
        data = file_source.read()
        try:
            if table_aware:
                return _load_table_aware(io.BytesIO(data), upload_name)
            pages = PyPDFParser().parse(Blob.from_data(data, path=upload_name))
        except ValueError:
            raise
        except Exception as e:
            raise ValueError("Could not read this file as a PDF.") from e
    else:
        if table_aware:
            return _load_table_aware(file_source, file_source)
        loader = PyPDFLoader(file_source)
        pages = loader.load()

    return _split_pages(pages)


def _split_pages(pages):
    if not pages or len(pages[0].page_content.strip()) < 50:
        raise ValueError(
            "Could not extract text from this PDF. "
            "It may be a scanned document — only text-based PDFs are supported."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(pages)

    for chunk in chunks:
        chunk.metadata["page"] = chunk.metadata.get("page", 0) + 1

    return assign_chunk_ids(chunks)


def _load_table_aware(path, source_name):
    chunks = extract_table_aware_chunks(path, source_name=source_name)
    if not chunks or sum(len(c.page_content.strip()) for c in chunks) < 50:
        raise ValueError(
            "Could not extract text from this PDF. "
            "It may be a scanned document — only text-based PDFs are supported."
        )
    return assign_chunk_ids(chunks)
