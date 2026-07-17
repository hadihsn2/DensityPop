"""
get_svi.py

Downloads Panoramax images
"""

import json
import requests
import shutil
import os
import time
import math
import geopandas as gpd
from PIL import Image
from io import BytesIO

####################################################################
# Define constants
#

# The Panoramax API endpoint to use
PANORAMAX_API = "https://api.panoramax.xyz/api"
# The GeoPackage input file
GPKG_FILE = "/home/rwenger/Documents/03_postdoc_urbantrees/data/processed/urbantreespeciesdataset/benchmark_dataset-time_series.gpkg"
# How many pictures you want (set to a huge number to process everything)
WANTED_PICTURES = 1_000_000
# Where to save pictures
PICTURES_OUTPUT_FOLDER = "./training_pictures"
# Wait time between API calls/downloads to avoid rate limiting
WAIT_TIME = 1.5
# Crop size (pixels) - 3840 in HD matches the FOV of 1024 in SD (180 degrees)
CROP_SIZE = 3840
# Bottom margin to avoid (0.0 to 1.0). 0.35 avoids the bottom 35% of the image.
BOTTOM_MARGIN_RATIO = 0.35
# Vertical center of the crop (0.5 = exact center)
CENTER_Y_RATIO = 0.5 

def calculate_bearing(lat1, lon1, lat2, lon2):
    """Calculate the bearing between two points."""
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    d_lon = lon2 - lon1
    x = math.sin(d_lon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - (math.sin(lat1) * math.cos(lat2) * math.cos(d_lon))
    initial_bearing = math.atan2(x, y)
    initial_bearing = math.degrees(initial_bearing)
    return (initial_bearing + 360) % 360

def crop_panoramax(img_content, camera_azimuth, target_bearing, fov=360):
    """Crop the equirectangular image centered on the target bearing."""
    img = Image.open(BytesIO(img_content))
    width, height = img.size
    
    # Calculate the angle of the target relative to the camera azimuth
    # In Panoramax, azimuth is the center of the image
    # The relative angle is target_bearing - camera_azimuth
    relative_angle = (target_bearing - camera_azimuth + 360) % 360
    
    # In an equirectangular image of 360, the center is at width/2
    # BUT Panoramax images usually have the azimuth at the horizontal center
    # So the pixel column is proportional to the relative angle
    # If relative_angle is 0, it's the center.
    # relative_angle ranges from -180 to 180
    if relative_angle > 180:
        relative_angle -= 360
        
    center_x = (width / 2) + (relative_angle * width / 360)
    center_x = center_x % width
    
    left = center_x - (CROP_SIZE / 2)
    top = (height / 2) - (CROP_SIZE / 2)
    right = center_x + (CROP_SIZE / 2)
    bottom = (height / 2) + (CROP_SIZE / 2)
    
    # Handle wrap-around for crop
    if left < 0:
        part1 = img.crop((width + left, top, width, bottom))
        part2 = img.crop((0, top, right, bottom))
        new_img = Image.new('RGB', (CROP_SIZE, CROP_SIZE))
        new_img.paste(part1, (0, 0))
        new_img.paste(part2, (part1.width, 0))
        return new_img
    elif right > width:
        part1 = img.crop((left, top, width, bottom))
        part2 = img.crop((0, top, right - width, bottom))
        new_img = Image.new('RGB', (CROP_SIZE, CROP_SIZE))
        new_img.paste(part1, (0, 0))
        new_img.paste(part2, (part1.width, 0))
        return new_img
    else:
        return img.crop((left, top, right, bottom))

####################################################################
# Read features from GPKG
print("Loading GPKG features...")
gdf = gpd.read_file(GPKG_FILE)
# Project to WGS84 for Panoramax API
gdf_wgs84 = gdf.to_crs(epsg=4326)

print(f"  - Found {len(gdf_wgs84)} features")

# Call Panoramax "Show me" API
print("Fetching metadata from Panoramax...")
pnmxPicturesData = []
for idx, row in gdf_wgs84.iterrows():
    centroid = row.geometry.centroid
    coords = (centroid.x, centroid.y)
    
    try:
        # Search for pictures near the tree
        pnmxResponse = requests.get(f"{PANORAMAX_API}/search?place_distance=3-15&place_position={coords[0]},{coords[1]}")
        pnmxResponseJson = pnmxResponse.json()

        if len(pnmxResponseJson["features"]) > 0:
            feature = pnmxResponseJson["features"][0]
            props = feature["properties"]
            
            print(f"  - Match found for feature {idx} @ {coords}")
            
            pnmxPicturesData.append({
                "id": feature["id"],
                "url": feature["assets"]["hd"]["href"], # Switch to HD
                "camera_azimuth": props.get("view:azimuth", 0),
                "camera_coords": feature["geometry"]["coordinates"],
                "target_coords": coords,
                "species": row["true_species"].replace(" ", "-"),
                "set": row["set"],
                "fid": idx # Using index as fid
            })

            if len(pnmxPicturesData) >= WANTED_PICTURES:
                break
        
        time.sleep(WAIT_TIME)
    except Exception as e:
        print(f"  - Request failed @ {coords}: {e}")
        continue

def crop_panoramax_improved(img_content, camera_azimuth, target_bearing):
    """Crop the equirectangular image centered on the target bearing, avoiding bottom band."""
    img = Image.open(BytesIO(img_content))
    width, height = img.size
    
    # Calculate the angle of the target relative to the camera azimuth
    relative_angle = (target_bearing - camera_azimuth + 360) % 360
    if relative_angle > 180:
        relative_angle -= 360
        
    center_x = (width / 2) + (relative_angle * width / 360)
    center_x = center_x % width
    
    # Vertical center based on ratio
    center_y = height * CENTER_Y_RATIO
    
    left = center_x - (CROP_SIZE / 2)
    top = center_y - (CROP_SIZE / 2)
    right = center_x + (CROP_SIZE / 2)
    bottom = center_y + (CROP_SIZE / 2)
    
    # Ensure we don't go into the bottom margin
    max_bottom = height * (1 - BOTTOM_MARGIN_RATIO)
    if bottom > max_bottom:
        diff = bottom - max_bottom
        bottom = max_bottom
        top -= diff
        
    # Ensure top is not negative
    if top < 0:
        top = 0
        # No shifting back down to keep the band away
        
    # Final check for bottom
    if bottom > height:
        bottom = height

    # Handle wrap-around for horizontal crop
    if left < 0:
        part1 = img.crop((int(width + left), int(top), int(width), int(bottom)))
        part2 = img.crop((0, int(top), int(right), int(bottom)))
        new_img = Image.new('RGB', (int(CROP_SIZE), int(bottom - top)))
        new_img.paste(part1, (0, 0))
        new_img.paste(part2, (int(part1.width), 0))
        return new_img
    elif right > width:
        part1 = img.crop((int(left), int(top), int(width), int(bottom)))
        part2 = img.crop((0, int(top), int(right - width), int(bottom)))
        new_img = Image.new('RGB', (int(CROP_SIZE), int(bottom - top)))
        new_img.paste(part1, (0, 0))
        new_img.paste(part2, (int(part1.width), 0))
        return new_img
    else:
        return img.crop((int(left), int(top), int(right), int(bottom)))

# Download and crop pictures
print("Processing pictures from Panoramax (HD)...")
shutil.rmtree(PICTURES_OUTPUT_FOLDER, ignore_errors=True)
os.makedirs(PICTURES_OUTPUT_FOLDER, exist_ok=True)

for data in pnmxPicturesData:
    picId = data["id"]
    picUrl = data["url"]
    filename = f"{data['species']}_{data['set']}_{data['fid']}.jpg"
    print(f"  - Processing {picUrl} (saving as {filename})")
    
    try:
        time.sleep(WAIT_TIME)
        picResponse = requests.get(picUrl)
        if picResponse.status_code == 200:
            # Calculate bearing from camera to target
            target_bearing = calculate_bearing(
                data["camera_coords"][1], data["camera_coords"][0],
                data["target_coords"][1], data["target_coords"][0]
            )
            
            # Crop the image with improved logic
            cropped_img = crop_panoramax_improved(
                picResponse.content, 
                data["camera_azimuth"], 
                target_bearing
            )
            
            # Save cropped image
            cropped_img.save(f"{PICTURES_OUTPUT_FOLDER}/{filename}")
            print(f"    -> Saved cropped image: {filename}")
            
    except Exception as e:
        print(f"  - Download/Processing failed for {picUrl}: {e}")
        continue



print("Done !")

