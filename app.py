"""
Web application for performing OCR and structured data extraction using the Mistral API.

This application exposes a simple interface for users to upload PDFs or images.  For PDF
documents it uploads the file to Mistral, retrieves a signed URL and then runs the OCR
service.  For images it encodes the file as base‑64 and sends it directly to the OCR
endpoint.  Once the OCR text is obtained, a subsequent call to a language model
(Pixtral 12B) converts the extracted text into a structured JSON response.  The
application is written with FastAPI and can be deployed inside a Docker container and
proxied via Traefik in a docker‑compose setup.

Environment variables:

```
MISTRAL_API_KEY: The API key for authenticating to Mistral.
MISTRAL_MODELS_OCR: Optional override for the OCR model name (defaults to "mistral-ocr-latest").
MISTRAL_MODELS_CHAT: Optional override for the model used when structuring the OCR output (defaults to "pixtral-12b-latest").
```

The API exposes two routes:

* `GET /` returns a simple HTML form for uploading a file.
* `POST /ocr` accepts a file upload and returns either the raw OCR result or the
  structured JSON depending on the query parameter `mode` ("ocr" or "structured").

The code deliberately avoids storing API keys in the repository.  You should set
`MISTRAL_API_KEY` in your environment or docker‑compose file before running.

References:
* Uploading files to Mistral and obtaining a signed URL is required before processing
  PDFs【622044747542930†L1600-L1645】.
* The OCR endpoint accepts either `FileChunk`, `DocumentURLChunk` or `ImageURLChunk` and
  supports optional parameters such as `include_image_base64` to return image
  snippets【622044747542930†L3729-L3751】.
"""

import base64
import json
import os
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from mistralai import Mistral
from mistralai.models import OCRResponse
from mistralai import DocumentURLChunk, ImageURLChunk, TextChunk


# Create FastAPI app
app = FastAPI(title="Mistral OCR Service")

# Configure templates (used for HTML form)
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))


def get_client() -> Mistral:
    """Instantiate the Mistral client using the API key from environment."""
    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError("Missing MISTRAL_API_KEY environment variable")
    return Mistral(api_key=api_key)


def replace_images_in_markdown(markdown_str: str, images_dict: dict, output_dir: Path) -> str:
    """
    Replace image placeholders in pandoc flavoured markdown with image file paths.

    Args:
        markdown_str: Markdown text containing image placeholders.
        images_dict: Dictionary mapping image IDs to base64 strings.
        output_dir: Directory to save the decoded images.

    Returns:
        Pandoc flavoured Markdown text with images replaced by file paths.
    """
    for img_name, base64_str in images_dict.items():
        # Decode the Base64 string
        if "," in base64_str:
            _, base64_data = base64_str.split(",", 1)
        else:
            base64_data = base64_str
        image_data = base64.b64decode(base64_data)

        # Save the image to a file
        image_path = output_dir / f"{img_name}.png"
        image_path.write_bytes(image_data)

        # Replace the placeholder with the image file path
        markdown_str = markdown_str.replace(f"![{img_name}]({img_name})", f"![{img_name}]({image_path})")
    return markdown_str


def get_combined_markdown(ocr_response: OCRResponse, output_dir: Path) -> str:
    """
    Combine OCR text and images into a single pandoc‑markdown document.

    Args:
        ocr_response: Response from OCR processing containing text and images.
        output_dir: Directory to save the decoded images.

    Returns:
        Combined pandoc flavour markdown string with embedded images.
    """
    markdowns: List[str] = []
    for page in ocr_response.pages:
        image_data: dict[str, str] = {}
        for img in page.images:
            image_data[img.id] = img.image_base64
        markdowns.append(replace_images_in_markdown(page.markdown, image_data, output_dir))
    return "\n\n".join(markdowns)


async def process_pdf(client: Mistral, uploaded_file: UploadFile, include_images: bool = True) -> OCRResponse:
    """
    Upload a PDF to Mistral, obtain a signed URL and run OCR on it.

    Args:
        client: Authenticated Mistral client.
        uploaded_file: Uploaded PDF file from the user.
        include_images: Whether to include images in the OCR response.

    Returns:
        OCRResponse object from the API.
    """
    # Read file into memory
    pdf_bytes = await uploaded_file.read()
    file_name = Path(uploaded_file.filename).stem

    # Upload the file
    upload = client.files.upload(
        file={"file_name": file_name, "content": pdf_bytes},
        purpose="ocr",
    )

    # Obtain signed URL for the uploaded document
    signed = client.files.get_signed_url(file_id=upload.id, expiry=1)

    # Run OCR
    ocr_response = client.ocr.process(
        document=DocumentURLChunk(document_url=signed.url),
        model=os.environ.get("MISTRAL_MODELS_OCR", "mistral-ocr-latest"),
        include_image_base64=include_images,
    )
    return ocr_response


async def process_image(client: Mistral, uploaded_file: UploadFile, include_images: bool = True) -> OCRResponse:
    """
    Encode an image and run OCR on it directly.

    Args:
        client: Authenticated Mistral client.
        uploaded_file: Uploaded image file.
        include_images: Unused for images (the API returns images by default).

    Returns:
        OCRResponse object from the API.
    """
    img_bytes = await uploaded_file.read()
    encoded = base64.b64encode(img_bytes).decode()
    mime_type = uploaded_file.content_type or "image/jpeg"
    base64_data_url = f"data:{mime_type};base64,{encoded}"

    # Run OCR
    ocr_response = client.ocr.process(
        document=ImageURLChunk(image_url=base64_data_url),
        model=os.environ.get("MISTRAL_MODELS_OCR", "mistral-ocr-latest"),
        include_image_base64=include_images,
    )
    return ocr_response


async def structure_ocr_response(client: Mistral, image_url: str, markdown: str) -> dict:
    """
    Use a language model to convert OCR markdown into a structured JSON object.

    Args:
        client: Authenticated Mistral client.
        image_url: Base64 data URL of the image (used to provide vision context).
        markdown: OCR result as markdown.

    Returns:
        Parsed JSON dictionary.
    """
    chat = client.chat.complete(
        model=os.environ.get("MISTRAL_MODELS_CHAT", "pixtral-12b-latest"),
        messages=[
            {
                "role": "user",
                "content": [
                    ImageURLChunk(image_url=image_url),
                    TextChunk(
                        text=(
                            f"This is the image's OCR in markdown:\n{markdown}\n.\n"
                            "Convert this into a sensible structured JSON response. "
                            "The output should strictly be JSON with no extra commentary"
                        )
                    ),
                ],
            }
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(chat.choices[0].message.content)


@app.get("/", response_class=HTMLResponse)
async def read_form(request: Request):
    """Render an HTML form for file upload."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/ocr")
async def ocr_endpoint(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("ocr"),
):
    """
    Perform OCR on an uploaded file and optionally return a structured JSON response.

    Parameters:
        file: The file to process (PDF or image).
        mode: Either "ocr" to return the raw markdown (with images) or "structured"
            to return the structured JSON response.
    """
    client = get_client()
    # Determine file type by extension
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()

    include_images = True
    if ext == ".pdf":
        ocr_response = await process_pdf(client, file, include_images)
    elif ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        ocr_response = await process_image(client, file, include_images)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    # When mode is "ocr" just return the combined markdown
    if mode == "ocr":
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            markdown = get_combined_markdown(ocr_response, tmp_path)
            return JSONResponse({"markdown": markdown})
    elif mode == "structured":
        # For images, we need the base64 data again for the chat call; for PDFs we
        # provide an empty image so the model focuses on the text
        if ext == ".pdf":
            image_url = ""
        else:
            # We have already read the file into memory in process_image; to reuse
            # the bytes we need to re-read them from UploadFile.  To avoid issues
            # with consumed streams we store the bytes earlier.
            file.file.seek(0)
            img_bytes = await file.read()
            mime_type = file.content_type or "image/jpeg"
            image_url = f"data:{mime_type};base64,{base64.b64encode(img_bytes).decode()}"
        # Use only the first page's markdown for structuring
        first_page_markdown = ocr_response.pages[0].markdown if ocr_response.pages else ""
        structured = await structure_ocr_response(client, image_url, first_page_markdown)
        return JSONResponse(structured)
    else:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")
