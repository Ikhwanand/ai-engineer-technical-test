import os
import sys
import base64
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.messages import HumanMessage

# Menambahkan folder backend ke path agar bisa import engine.py
sys.path.append(os.path.abspath("../01-rag/backend"))
from engine import ocr_page_nvidia

# Load environment variables
load_dotenv(dotenv_path="../01-rag/backend/.env")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")


def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def generate_html_with_vlm(image_b64, ocr_text):
    # Initialize ChatNVIDIA with Qwen 3.5
    client = ChatNVIDIA(
        model="qwen/qwen3.5-397b-a17b",
        api_key=NVIDIA_API_KEY,
        temperature=0.6,
        top_p=0.95,
        max_completion_tokens=16384,
    )

    prompt = f"""
    You are a professional frontend developer. 
    Analyze the provided image and the extracted OCR text below.
    Convert this PPT slide into a clean, modern, and responsive HTML5 file using Vanilla CSS.
    
    OCR TEXT:
    {ocr_text}
    
    INSTRUCTIONS:
    1. Use semantic HTML5.
    2. Use Vanilla CSS (internal in <style> tag).
    3. Make it look professional, semantically correct, and visually similar to the original slide.
    4. Focus on preserving the layout, colors, and font weights.
    5. Ensure the typography is clean.
    6. Return ONLY the HTML code. Do not include your thinking process or reasoning in the final output, only the code.
    """

    # Multimodal message content
    message_content = [
        {"type": "text", "text": prompt},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
        },
    ]

    # Get response from Qwen with thinking enabled
    print("  Qwen is thinking and generating code...")
    response = client.invoke(
        [HumanMessage(content=message_content)],
        chat_template_kwargs={"enable_thinking": True},
    )

    content = response.content

    # Clean up the markdown if present
    if "```html" in content:
        content = content.split("```html")[1].split("```")[0]
    elif "```" in content:
        content = content.split("```")[1].split("```")[0]

    return content.strip()


def main():
    # Folder data relatif dari root project atau dari lokasi script
    data_dir = "./data"  # Define the directory where the image files are located

    if not os.path.exists(data_dir):
        print(f"Directory not found: {data_dir}")
        return

    # Get all page images
    images = sorted(
        [
            f
            for f in os.listdir(data_dir)
            if f.startswith("Profile Image Studio") and f.endswith(".jpg")
        ]
    )

    if not images:
        print("No images found in data directory.")
        return

    for i, img_name in enumerate(images):
        page_num = i + 1
        img_path = os.path.join(data_dir, img_name)
        print(f"Processing Page {page_num}: {img_name}...")

        # Read image as bytes for the engine function
        with open(img_path, "rb") as f:
            img_bytes = f.read()
            img_b64 = base64.b64encode(img_bytes).decode()

        # Step 1: OCR menggunakan fungsi dari engine.py
        print(f"  Extracting OCR via engine.ocr_page_nvidia...")
        ocr_text = ocr_page_nvidia(img_bytes)

        # Step 2: Generate HTML with Qwen
        print(f"  Generating HTML via Qwen...")
        html_content = generate_html_with_vlm(img_b64, ocr_text)

        if html_content:
            output_file = f"page_{page_num}.html"
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(html_content)
            print(f"  Success! Saved to {output_file}")
        else:
            print(f"  Failed to generate HTML for Page {page_num}")


if __name__ == "__main__":
    main()
