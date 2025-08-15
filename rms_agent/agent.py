import os 
from dotenv import load_dotenv

from google.adk.agents import Agent 
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.function_tool import FunctionTool

from pptx import Presentation
import fitz  # PyMuPDF

import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
from pptx.enum.shapes import MSO_SHAPE_TYPE
import io
import cv2
import numpy as np

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
openai_model = LiteLlm(model="openai/gpt-4o-mini")

RUBRIC = """
You are a presentation review expert. For each slide's content, return:
- Score (1–10)
- 2–4 concise, actionable bullets with SPECIFIC fixes the user can implement immediately

Focus areas:
• Message clarity (is the main point obvious?)
• Text density (too much/too little text?)
• Professional tone & grammar (fix any errors by providing corrected text)
• Readability & flow (logical structure, easy to scan)
• Content effectiveness (does this slide serve its purpose?)

CRITICAL INSTRUCTIONS:
- NEVER mention OCR, transcription errors, or text extraction in your feedback
- When you find grammar/spelling errors, provide the EXACT corrected sentence
- When text can be simplified, provide the EXACT simplified version
- Give concrete, implementable changes, not vague suggestions
- For infographics: Ensure all text/numbers are clear and the visual communicates meaningful information

INFOGRAPHIC SLIDES: If you see "[VISUAL LAYOUT:" indicators, this slide uses diagrams/infographics.
- Check that all labels, numbers, and text within the visual are clear and readable
- Verify the infographic conveys useful, specific information (not just decoration)
- Ensure the visual story matches and supports the slide's purpose
- Don't critique "structure" - the visual IS the structure

Scoring guideline:
9–10 excellent; 7–8 good (minor fixes); 5–6 fair; 3–4 poor; 1–2 very poor.

Be specific. Always include at least one concrete suggestion for improvement.
Format strictly as:

SCORING:
9–10: Excellent, minimal changes needed
7–8: Good with minor improvements  
5–6: Needs several fixes but salvageable
3–4: Major problems requiring significant revision
1–2: Poor, needs complete overhaul

FORMAT:
Slide n — Score: X/10
- [Specific actionable fix with exact text when applicable]
- [Another concrete improvement]
- [etc.]
"""

def preprocess_image_for_ocr(image: Image.Image) -> list[Image.Image]:
    """
    Apply multiple preprocessing techniques to improve OCR accuracy.
    Returns a list of processed images to try OCR on.
    """
    processed_images = []
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize image if too small (OCR works better on larger images)
    width, height = image.size
    if width < 1000 or height < 1000:
        scale_factor = max(1000/width, 1000/height, 2.0)  # At least 2x scaling
        new_size = (int(width * scale_factor), int(height * scale_factor))
        image = image.resize(new_size, Image.LANCZOS)
    
    # Original image (potentially resized)
    processed_images.append(image)
    
    # Convert to grayscale
    gray_image = image.convert('L')
    processed_images.append(gray_image)
    
    # Multiple contrast enhancements
    for contrast_factor in [1.5, 2.0, 3.0]:
        enhancer = ImageEnhance.Contrast(gray_image)
        high_contrast = enhancer.enhance(contrast_factor)
        processed_images.append(high_contrast)
    
    # Enhance sharpness
    enhancer = ImageEnhance.Sharpness(gray_image)
    sharp_image = enhancer.enhance(2.0)
    processed_images.append(sharp_image)
    
    # Enhance brightness for dark text on light backgrounds
    enhancer = ImageEnhance.Brightness(gray_image)
    bright_image = enhancer.enhance(1.2)
    processed_images.append(bright_image)
    
    # Apply threshold using OpenCV for better text detection
    try:
        # Convert PIL to OpenCV format
        cv_image = cv2.cvtColor(np.array(gray_image), cv2.COLOR_RGB2BGR)
        gray_cv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        # Apply different thresholding techniques
        _, thresh1 = cv2.threshold(gray_cv, 127, 255, cv2.THRESH_BINARY)
        _, thresh2 = cv2.threshold(gray_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Adaptive threshold for varying lighting conditions
        adapt_thresh1 = cv2.adaptiveThreshold(gray_cv, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
        adapt_thresh2 = cv2.adaptiveThreshold(gray_cv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        
        # Invert thresholds (for white text on dark backgrounds)
        thresh1_inv = cv2.bitwise_not(thresh1)
        thresh2_inv = cv2.bitwise_not(thresh2)
        adapt_thresh1_inv = cv2.bitwise_not(adapt_thresh1)
        
        # Convert back to PIL
        processed_images.extend([
            Image.fromarray(thresh1),
            Image.fromarray(thresh2),
            Image.fromarray(adapt_thresh1),
            Image.fromarray(adapt_thresh2),
            Image.fromarray(thresh1_inv),
            Image.fromarray(thresh2_inv),
            Image.fromarray(adapt_thresh1_inv)
        ])
        
        # Apply morphological operations to clean up the image
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        morph = cv2.morphologyEx(thresh2, cv2.MORPH_CLOSE, kernel)
        processed_images.append(Image.fromarray(morph))
        
        # Dilate text to make it thicker (helps with thin fonts)
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        dilated = cv2.dilate(thresh2, kernel_dilate, iterations=1)
        processed_images.append(Image.fromarray(dilated))
        
        # Try edge detection + dilation for outline text
        edges = cv2.Canny(gray_cv, 50, 150)
        edges_dilated = cv2.dilate(edges, kernel_dilate, iterations=2)
        processed_images.append(Image.fromarray(edges_dilated))
        
    except Exception as e:
        print(f"OpenCV processing failed: {e}")
    
    return processed_images

def detect_visual_layout(image_bytes: bytes) -> str:
    """
    Analyze the image to detect visual layout patterns like diagrams, charts, etc.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        
        # Detect circles (for Venn diagrams, circular elements)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 50, param1=50, param2=30, minRadius=30, maxRadius=300)
        
        # Detect rectangles/boxes
        contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rectangles = []
        for contour in contours:
            approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            if len(approx) == 4:
                rectangles.append(approx)
        
        # Detect lines (for arrows, connectors)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=50, maxLineGap=10)
        
        # Analyze layout
        layout_description = ""
        
        if circles is not None and len(circles[0]) >= 2:
            if len(circles[0]) == 3:
                layout_description += "[VISUAL LAYOUT: Three overlapping circles - likely Venn diagram or process flow] "
            else:
                layout_description += f"[VISUAL LAYOUT: {len(circles[0])} circular elements arranged spatially] "
        
        if len(rectangles) >= 3:
            layout_description += f"[VISUAL LAYOUT: {len(rectangles)} rectangular boxes/panels arranged in layout] "
        
        if lines is not None and len(lines) > 5:
            layout_description += "[VISUAL LAYOUT: Contains connecting lines, arrows, or flow indicators] "
        
        # Check for common infographic patterns
        height, width = gray.shape
        if circles is not None and len(circles[0]) >= 3:
            # Check if circles are arranged horizontally (like slide 12)
            circle_centers = [(int(x), int(y)) for x, y, r in circles[0]]
            if len(circle_centers) >= 3:
                y_positions = [y for x, y in circle_centers]
                if max(y_positions) - min(y_positions) < height * 0.2:  # Horizontally aligned
                    layout_description += "[VISUAL LAYOUT: Horizontal sequence/equation format with circular elements] "
        
        return layout_description.strip()
        
    except Exception as e:
        return ""

def extract_text_with_advanced_ocr(image_bytes: bytes, ocr_lang: str = "eng") -> str:
    """
    Enhanced OCR function that tries multiple preprocessing techniques and OCR configurations.
    """
    if not image_bytes:
        return ""
    
    try:
        # Load the image
        image = Image.open(io.BytesIO(image_bytes))
        
        # Get multiple processed versions of the image
        processed_images = preprocess_image_for_ocr(image)
        
        # Detect visual layout first
        layout_info = detect_visual_layout(image_bytes)
        
        # Different OCR configurations to try
        ocr_configs = [
            '--psm 6',  # Assume single uniform block of text
            '--psm 8',  # Treat image as single word
            '--psm 13', # Raw line. Treat image as single text line
            '--psm 3',  # Fully automatic page segmentation (default)
            '--psm 4',  # Assume single column of text of variable sizes
            '--psm 11', # Sparse text. Find as much text as possible
            '--psm 12', # Sparse text with OSD
        ]
        
        all_texts = []
        
        # Try OCR on each processed image with each configuration
        for proc_img in processed_images:
            for config in ocr_configs:
                try:
                    text = pytesseract.image_to_string(proc_img, lang=ocr_lang, config=config)
                    if text and text.strip():
                        all_texts.append(text.strip())
                except Exception:
                    continue
        
        # Remove duplicates and combine results
        unique_texts = []
        seen = set()
        for text in all_texts:
            # Normalize text for comparison
            normalized = ' '.join(text.split())
            if normalized and normalized not in seen:
                seen.add(normalized)
                unique_texts.append(text)
        
        # Return the longest/most comprehensive result with layout info
        if unique_texts:
            # Sort by length and return the longest one that seems most complete
            best_text = max(unique_texts, key=len)
            if layout_info:
                return f"{layout_info}\n\n{best_text}"
            return best_text
        
        return ""
        
    except Exception as e:
        print(f"OCR extraction failed: {e}")
        return ""

def extract_slide_text(
    file_path: str,
    always_ocr_images: bool = True,
    ocr_pdf_if_sparse: bool = True,
    pdf_sparse_char_threshold: int = 50,
    ocr_lang: str = "eng",
) -> list[tuple[int, str, bool, int]]:
    """
    Enhanced version that ALWAYS OCRs all images found, in addition to extracting native text.
    
    Returns a list of (slide_number, text, has_images, image_count).

    Behavior:
    - PPTX: Extract text from shapes AND OCR all images found (always)
    - PDF: Use native text AND OCR all embedded images; if text sparse, OCR entire page
    """
    file_path = file_path.strip('"').strip("'")
    results: list[tuple[int, str, bool, int]] = []

    def _collect_text_and_images_from_shapes(shapes) -> tuple[list[str], list[bytes]]:
        ordered = sorted(list(shapes), key=lambda s: (getattr(s, "top", 0), getattr(s, "left", 0)))
        texts, images = [], []
        
        for shape in ordered:
            # Extract text frames
            if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
                txt = shape.text_frame.text or ""
                if txt.strip():
                    texts.append(txt)

            # Extract table text
            if getattr(shape, "has_table", False):
                try:
                    tbl_txts = []
                    for row in shape.table.rows:
                        for cell in row.cells:
                            c = (cell.text or "").strip()
                            if c:
                                tbl_txts.append(c)
                    if tbl_txts:
                        texts.append("\n".join(tbl_txts))
                except Exception:
                    pass

            # Handle grouped shapes recursively
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP and hasattr(shape, "shapes"):
                sub_texts, sub_images = _collect_text_and_images_from_shapes(shape.shapes)
                texts.extend(sub_texts)
                images.extend(sub_images)

            # Extract images
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE or hasattr(shape, "image"):
                try:
                    blob = shape.image.blob
                    if isinstance(blob, (bytes, bytearray)):
                        images.append(bytes(blob))
                except Exception as e:
                    print(f"Failed to extract image: {e}")

            # Fallback text extraction
            if hasattr(shape, "text"):
                fb = (shape.text or "").strip()
                if fb and fb not in texts:
                    texts.append(fb)

        return texts, images

    def _extract_all_images_from_slide(slide) -> list[bytes]:
        """Extract ALL images from a slide, including background and related images."""
        all_images = []
        
        # Get images from shapes
        _, shape_images = _collect_text_and_images_from_shapes(slide.shapes)
        all_images.extend(shape_images)
        
        # Get background and related images
        try:
            slide_part = slide.part
            
            # Check slide background
            if hasattr(slide_part, 'related_parts'):
                for rel in slide_part.related_parts.values():
                    content_type = getattr(rel, 'content_type', '')
                    if content_type.startswith('image/'):
                        blob = getattr(rel, 'blob', None) or getattr(rel, '_blob', None)
                        if isinstance(blob, (bytes, bytearray)):
                            all_images.append(bytes(blob))
            
            # Also check the presentation's image parts
            try:
                prs_part = slide_part.package.part_related_by('http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument')
                if hasattr(prs_part, 'related_parts'):
                    for rel in prs_part.related_parts.values():
                        content_type = getattr(rel, 'content_type', '')
                        if content_type.startswith('image/'):
                            blob = getattr(rel, 'blob', None) or getattr(rel, '_blob', None)
                            if isinstance(blob, (bytes, bytearray)) and blob not in all_images:
                                all_images.append(bytes(blob))
            except Exception:
                pass
                
        except Exception as e:
            print(f"Failed to extract related images: {e}")
        
        return all_images

    def _extract_images_from_pdf_page(page) -> list[bytes]:
        """Extract all images from a PDF page."""
        images = []
        try:
            image_list = page.get_images(full=True)
            for img_index, img in enumerate(image_list):
                try:
                    # Get image data
                    xref = img[0]
                    base_image = page.parent.extract_image(xref)
                    image_bytes = base_image["image"]
                    images.append(image_bytes)
                except Exception as e:
                    print(f"Failed to extract PDF image {img_index}: {e}")
        except Exception as e:
            print(f"Failed to get images from PDF page: {e}")
        
        return images

    # Process PPTX files
    if file_path.lower().endswith(".pptx"):
        prs = Presentation(file_path)
        for idx, slide in enumerate(prs.slides, start=1):
            # Extract native text
            text_chunks, _ = _collect_text_and_images_from_shapes(slide.shapes)

            # Add speaker notes
            try:
                if getattr(slide, "has_notes_slide", False) and slide.notes_slide:
                    notes_tf = slide.notes_slide.notes_text_frame
                    if notes_tf and (notes_tf.text or "").strip():
                        text_chunks.append(f"[Notes]\n{notes_tf.text.strip()}")
            except Exception:
                pass

            # Get ALL images from the slide
            all_images = _extract_all_images_from_slide(slide)
            has_images = len(all_images) > 0

            # Always OCR all images if they exist
            ocr_texts = []
            if always_ocr_images and all_images:
                for i, image_blob in enumerate(all_images):
                    ocr_text = extract_text_with_advanced_ocr(image_blob, ocr_lang)
                    if ocr_text:
                        ocr_texts.append(f"[OCR from Image {i+1}]\n{ocr_text}")

            # Combine all text sources
            all_text_chunks = text_chunks + ocr_texts
            final_text = "\n".join(t for t in all_text_chunks if t.strip()).strip()

            results.append((idx, final_text, has_images, len(all_images)))

    # Process PDF files
    elif file_path.lower().endswith(".pdf"):
        doc = fitz.open(file_path)
        for idx, page in enumerate(doc, start=1):
            # Extract native text
            native_text = (page.get_text() or "").strip()
            
            # Extract all images from the page
            page_images = _extract_images_from_pdf_page(page)
            has_images = len(page_images) > 0

            # Always OCR all images if they exist
            ocr_texts = []
            if always_ocr_images and page_images:
                for i, image_blob in enumerate(page_images):
                    ocr_text = extract_text_with_advanced_ocr(image_blob, ocr_lang)
                    if ocr_text:
                        ocr_texts.append(f"[OCR from Image {i+1}]\n{ocr_text}")

            # OCR entire page if text is sparse
            page_ocr_text = ""
            if ocr_pdf_if_sparse and len(native_text) < pdf_sparse_char_threshold:
                try:
                    zoom = 2.0
                    mat = fitz.Matrix(zoom, zoom)
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    img_data = pix.tobytes("png")
                    page_ocr_text = extract_text_with_advanced_ocr(img_data, ocr_lang)
                    if page_ocr_text:
                        page_ocr_text = f"[OCR from Full Page]\n{page_ocr_text}"
                except Exception as e:
                    print(f"Failed to OCR full page: {e}")

            # Combine all text sources
            text_sources = [native_text] + ocr_texts + ([page_ocr_text] if page_ocr_text else [])
            final_text = "\n".join(t for t in text_sources if t.strip()).strip()

            results.append((idx, final_text, has_images, len(page_images)))
    else:
        raise ValueError("Unsupported file type. Provide a .pptx or .pdf")

    return results

extract_tool = FunctionTool(func=extract_slide_text)

root_agent = Agent(
    name="RateMySlides_Agent",
    model=openai_model,
    description= "Rates slides per slide (text-focused) and returns score + concise, actionable feedback.",
    instruction= RUBRIC,
    tools=[extract_tool],
)

def rate_file(file_path: str) -> str:
    slides = extract_slide_text(file_path)
    outputs = []
    for n, text, has_images, image_count in slides:
        slide_text = text if text else "[No extractable text on this slide]"
        img_hint = (
            f"(Slide contains images: YES; count: {image_count}. "
            f"Text includes OCR results from images with visual layout analysis. "
            f"This slide appears to be an infographic/diagram - consider visual design in your feedback. "
            f"Do NOT recommend 'add images' unless suggesting replacement/consolidation.)"
            if has_images else
            "(Slide contains images: NO.)"
        )
        user_msg = (
            f"{img_hint}\n\n"
            f"Evaluate this slide's text (includes OCR from images).\n\n"
            f"Slide {n}:\n{slide_text}\n"
        )
        result = openai_model.generate(
            system=RUBRIC,
            user=user_msg,
            temperature=0.2
        )
        outputs.append(result.strip())
    return "\n\n".join(outputs)