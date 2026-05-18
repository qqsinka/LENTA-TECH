1. Visualize frames: initial, each step of processing
2. Create frame merging
3. Visualize frame merging and diffs from upscaled frames
4. Test preprocessing:
- crop to edges to ensure merging works out (use QR and barcode bounding boxes to make rotation and location match)
- upscale-and-merge pairwise
- remove motion blur
- apply undistort
- weight each crop for merging by contrast in 64x64 chunks to compensate for uneven lighting
- rotate so that barcode and qr are vertical
5. OCR bounding box processing logic:
- prices are a big block with N numbers next to a small block with two numbers
- discount with card starts with - and ends with %
- price_default is close to "Без карты" (or highest), price_card to "По карте" или "С картой" WITHOUT anything else, price_discount to "По карте" WITH extra stuff (or lowest that isn't price_card)
- id_sku is two six-digit numbers side by side
- the only datetime is print_datetime
- QR fields deciphered from QR
- product_name extracted from db_hack.csv and cross-checked against the barcode