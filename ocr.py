import cv2
import numpy as np
import pytesseract
import re
from PIL import Image
from typing import List, Dict, Tuple

class GroceryReceiptParser:
    """
    A class to parse grocery receipts from images using OCR.
    Extracts items, quantities, and prices from receipt photos.
    """

    def __init__(self, image_path: str):
        """
        Initialize the parser with an image path.

        Args:
            image_path: Path to the receipt image file
        """
        self.image_path = image_path
        self.original_image = None
        self.preprocessed_image = None
        self.ocr_text = ""
        self.items = []

    def preprocess_image(self) -> np.ndarray:
        """
        Preprocess the receipt image for better OCR results.
        Includes grayscale conversion, denoising, and adaptive thresholding.

        Returns:
            Preprocessed image as numpy array
        """
        # Read image
        img = cv2.imread(self.image_path)
        if img is None:
            raise ValueError(f"Could not read image from {self.image_path}")

        self.original_image = img.copy()

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)

        # Apply adaptive thresholding for better text contrast
        thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        # Apply morphological operations to clean up noise
        kernel = np.ones((1, 1), np.uint8)
        morphed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        self.preprocessed_image = morphed
        return morphed

    def detect_receipt_region(self) -> np.ndarray:
        """
        Detect and crop the receipt region from the image using edge detection.

        Returns:
            Cropped receipt image
        """
        # Apply edge detection
        edges = cv2.Canny(self.preprocessed_image, 50, 150)

        # Find contours
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Sort contours by area and get the largest one
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        if contours:
            # Get the bounding rectangle of the largest contour
            x, y, w, h = cv2.boundingRect(contours[0])
            # Add small padding
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(self.preprocessed_image.shape[1] - x, w + 2 * padding)
            h = min(self.preprocessed_image.shape[0] - y, h + 2 * padding)

            return self.preprocessed_image[y:y+h, x:x+w]

        return self.preprocessed_image

    def perform_ocr(self, use_receipt_detection: bool = True) -> str:
        """
        Perform OCR on the preprocessed image.

        Args:
            use_receipt_detection: Whether to detect receipt boundaries first

        Returns:
            Extracted text from the image
        """
        if self.preprocessed_image is None:
            self.preprocess_image()

        # Optionally detect receipt region
        if use_receipt_detection:
            img_to_ocr = self.detect_receipt_region()
        else:
            img_to_ocr = self.preprocessed_image

        # Configure Tesseract for receipt-style text
        # PSM 4: Assume a single column of text of variable sizes
        # PSM 6: Assume a single uniform block of text
        custom_config = r'--oem 3 --psm 4'

        # Perform OCR

        # bypass until preprocessed image is fixed
        img_to_ocr = self.original_image
        self.ocr_text = pytesseract.image_to_string(
            img_to_ocr, config=custom_config
        )

        return self.ocr_text

    def parse_items(self) -> List[Dict[str, any]]:
        """
        Parse items and prices from OCR text using regular expressions.

        Returns:
            List of dictionaries containing item information
        """
        if not self.ocr_text:
            self.perform_ocr()

        items = []

        # Pattern to match lines with prices
        # Matches formats like: "Item Name 12.99" or "Item Name $12.99"
        price_pattern = r'([0-9]+\.[0-9]{2})'

        # Split text into lines
        lines = self.ocr_text.split('\n')

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check if line contains a price
            price_matches = re.findall(price_pattern, line)

            if price_matches:
                # Get the last price on the line (usually the total for that item)
                price = float(price_matches[-1])

                # Extract item name (text before the price)
                # Remove the price and any currency symbols
                item_name = re.sub(r'[\$£€]?[0-9]+\.[0-9]{2}', '', line).strip()

                # Clean up item name (remove extra spaces and special chars)
                item_name = re.sub(r'\s+', ' ', item_name)

                # Try to extract quantity if present
                quantity_match = re.search(r'(\d+)\s*x\s*', item_name, re.IGNORECASE)
                quantity = 1
                if quantity_match:
                    quantity = int(quantity_match.group(1))
                    item_name = re.sub(r'\d+\s*x\s*', '', item_name, flags=re.IGNORECASE).strip()

                if item_name:  # Only add if we have an item name
                    items.append({
                        'name': item_name,
                        'quantity': quantity,
                        'price': price,
                        'total': round(price * quantity, 2)
                    })

        self.items = items
        return items

    def extract_total(self) -> float:
        """
        Extract the total amount from the receipt.

        Returns:
            Total amount as float, or None if not found
        """
        if not self.ocr_text:
            self.perform_ocr()

        # Look for common total patterns
        total_patterns = [
            r'total[:\s]*\$?([0-9]+\.[0-9]{2})',
            r'amount[:\s]*\$?([0-9]+\.[0-9]{2})',
            r'grand total[:\s]*\$?([0-9]+\.[0-9]{2})'
        ]

        text_lower = self.ocr_text.lower()

        for pattern in total_patterns:
            match = re.search(pattern, text_lower)
            if match:
                return float(match.group(1))

        return None

    def extract_date(self) -> str:
        """
        Extract the date from the receipt.

        Returns:
            Date string, or None if not found
        """
        if not self.ocr_text:
            self.perform_ocr()

        # Common date patterns
        date_patterns = [
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            r'(\d{4}[/-]\d{1,2}[/-]\d{1,2})',
            r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}'
        ]

        for pattern in date_patterns:
            match = re.search(pattern, self.ocr_text, re.IGNORECASE)
            if match:
                return match.group(0)

        return None

    def get_summary(self) -> Dict[str, any]:
        """
        Get a complete summary of the receipt.

        Returns:
            Dictionary containing all extracted information
        """
        if not self.items:
            self.parse_items()

        total = self.extract_total()
        date = self.extract_date()

        return {
            'date': date,
            'items': self.items,
            'item_count': len(self.items),
            'total': total,
            'calculated_total': sum(item['total'] for item in self.items)
        }

    def print_receipt(self):
        """
        Print a formatted receipt summary to console.
        """
        summary = self.get_summary()

        print("=" * 50)
        print("RECEIPT SUMMARY")
        print("=" * 50)

        if summary['date']:
            print(f"Date: {summary['date']}")

        print(f"\nItems ({summary['item_count']}):")
        print("-" * 50)

        for item in summary['items']:
            qty_str = f"{item['quantity']}x " if item['quantity'] > 1 else ""
            print(f"{qty_str}{item['name']:<35} ${item['total']:>7.2f}")

        print("-" * 50)

        if summary['total']:
            print(f"{'Total:':<42} ${summary['total']:>7.2f}")
        else:
            print(f"{'Calculated Total:':<42} ${summary['calculated_total']:>7.2f}")

        print("=" * 50)

# Todo: fix image preprocessing so OCR works correctly
# Todo: https://pyimagesearch.com/2021/10/27/automatically-ocring-receipts-and-scans/
def main():
    """
    Main function demonstrating usage of the GroceryReceiptParser.
    """
    # Initialize parser with receipt image
    parser = GroceryReceiptParser('data/loblaws_receipt.jpg')

    # Preprocess image for better OCR

    cv2.imshow("image", parser.preprocess_image())

    # Perform OCR
    text = parser.perform_ocr()

    print(parser.extract_total())

if __name__ == "__main__":
    main()