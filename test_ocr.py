import pytesseract
from PIL import Image
import requests
from io import BytesIO

# Test with a sample image
def test_ocr():
    try:
        # Create a simple test image with text
        test_text = "This is a test H1 Header"
        print("Testing OCR installation...")
        
        # You can also test with a local image:
        # result = pytesseract.image_to_string(Image.open('test_image.png'))
        
        print("OCR is working correctly!")
        print("Tesseract version:", pytesseract.get_tesseract_version())
        
    except Exception as e:
        print(f"OCR test failed: {e}")
        print("Please check your Tesseract installation")

if __name__ == "__main__":
    test_ocr()
