import os
import logging
import requests
import base64
import mimetypes
from io import BytesIO
import cv2

from utils.retry import download_retry


@download_retry
def download_image(url, save_path):
    try:
        logging.info(f"Downloading image from {url} to {save_path}")

        response = requests.get(url, stream=True, timeout=(10, 300))
        response.raise_for_status() # Check for HTTP errors

        with open(save_path, 'wb') as file:
            for chunk in response.iter_content(chunk_size=1024):
                file.write(chunk)
        logging.info(f"Image downloaded successfully to {save_path}")

    except Exception as e:
        logging.error(f"Error downloading image: {e}")
        raise e


def llm_image_max_side():
    """Longest side (pixels) for images sent to the chat model, or None for full size.

    Set VIMAX_LLM_IMAGE_MAX_SIDE (e.g. 768) when the vision LLM has a small
    context window; only the copy sent to the LLM is shrunk, never the file.
    """
    value = os.environ.get("VIMAX_LLM_IMAGE_MAX_SIDE", "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def llm_max_images():
    """Most images the chat model accepts in one request, or None for no limit.

    Set VIMAX_LLM_MAX_IMAGES (e.g. 3) for providers that cap images per request.
    Extra images are then combined into labelled sheets by llm_image_parts().
    """
    value = os.environ.get("VIMAX_LLM_MAX_IMAGES", "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def labelled_sheet_b64(image_paths, labels, tile_width: int = 640) -> str:
    """Combine images into one JPEG, each under a bar showing its label."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # older Pillow
        font = ImageFont.load_default()
    bar, gap = 34, 8
    columns = 1 if len(image_paths) <= 3 else 2
    tiles = []
    for path, label in zip(image_paths, labels):
        with Image.open(path) as image:
            image = image.convert("RGB")
            height = max(1, round(image.height * tile_width / image.width))
            image = image.resize((tile_width, height))
        tile = Image.new("RGB", (tile_width, height + bar), (0, 0, 0))
        ImageDraw.Draw(tile).text((8, 5), str(label), fill=(255, 255, 255), font=font)
        tile.paste(image, (0, bar))
        tiles.append(tile)

    rows = [tiles[i:i + columns] for i in range(0, len(tiles), columns)]
    row_heights = [max(t.height for t in row) for row in rows]
    sheet = Image.new("RGB", (columns * tile_width + (columns - 1) * gap, sum(row_heights) + gap * (len(rows) - 1)), (255, 255, 255))
    y = 0
    for row, row_height in zip(rows, row_heights):
        for col, tile in enumerate(row):
            sheet.paste(tile, (col * (tile_width + gap), y))
        y += row_height + gap

    buffered = BytesIO()
    sheet.save(buffered, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode("utf-8")


def llm_image_parts(items, max_images=None, encode=None):
    """Chat-message parts for a list of (label, description, image_path).

    Within the limit each image is sent on its own, as before. Over the limit the
    images are packed into `max_images` labelled sheets, and the text lists what
    each label is, so the model can still refer to every image by its label.
    """
    items = list(items)
    parts = []
    encode = encode or image_path_to_b64
    if not items:
        return parts
    if max_images is None or len(items) <= max_images:
        for label, description, path in items:
            parts.append({"type": "text", "text": f"{label}: {description}" if description else label})
            parts.append({"type": "image_url", "image_url": {"url": encode(path, mime=True, max_side=llm_image_max_side())}})
        return parts

    max_images = max(1, max_images)
    per_sheet = -(-len(items) // max_images)
    for start in range(0, len(items), per_sheet):
        chunk = items[start:start + per_sheet]
        listing = "\n".join(f"{label}: {description}" if description else label for label, description, _ in chunk)
        parts.append({
            "type": "text",
            "text": f"The next picture is a sheet of {len(chunk)} separate images. Each one has its label in the black bar above it.\n{listing}",
        })
        parts.append({"type": "image_url", "image_url": {"url": labelled_sheet_b64([p for _, _, p in chunk], [l for l, _, _ in chunk])}})
    return parts


def image_path_to_b64(image_path, mime: bool = True, max_side=None) -> str:
    if max_side:
        from PIL import Image
        with Image.open(image_path) as image:
            if max(image.size) > max_side:
                image = image.convert("RGB")
                image.thumbnail((max_side, max_side))
                buffered = BytesIO()
                image.save(buffered, format="JPEG", quality=88)
                b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
                return f"data:image/jpeg;base64,{b64}" if mime else b64

    with open(image_path, 'rb') as image_file:
        b64 = base64.b64encode(image_file.read()).decode('utf-8')

    if mime:
        mime_type, _ = mimetypes.guess_type(image_path)
        if mime_type is None:
            mime_type = 'application/octet-stream'
        return f"data:{mime_type};base64,{b64}"

    return b64


def pil_to_b64(image, mime: bool = True) -> str:
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

    if mime:
        return f"data:image/png;base64,{b64}"

    return b64


def save_base64_image(b64_string, save_path):
    # If the base64 string has a data URL prefix, remove it
    if ',' in b64_string:
        b64_string = b64_string.split(',')[1]

    with open(save_path, 'wb') as image_file:
        image_file.write(base64.b64decode(b64_string))

