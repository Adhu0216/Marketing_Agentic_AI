
from pypdf import PdfReader


def load_pdf(file_path: str) -> str:
    """
    Read a PDF file and extract its text.
    """

    reader = PdfReader(file_path)

    extracted_text = []

    for page in reader.pages:
        text = page.extract_text()

        if text:
            extracted_text.append(text)

    return "\n".join(extracted_text)
