import ee
import os
import requests
import zipfile
import io
from tqdm import tqdm
import math

def init_ee():
    """Initializes Google Earth Engine."""
    try:
        ee.Initialize(project='satellite-reconstruction') # The user will need to change this if they use a different project ID
        print("Earth Engine initialized successfully.")
    except Exception as e:
        print("Failed to initialize Earth Engine. Please run 'earthengine authenticate' first.")
        print(f"Error: {e}")
        # ee.Authenticate() # In an automated script, asking the user to authenticate if it fails is better.
        raise e

def get_sentinel2_image(roi, date_start, date_end, cloud_cover_max=10):
    """Fetches a median mosaic of Sentinel-2 images over an ROI."""
    collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
        .filterBounds(roi) \
        .filterDate(date_start, date_end) \
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_cover_max))
    
    # Select RGB bands (B4=Red, B3=Green, B2=Blue)
    # 10m spatial resolution
    image = collection.select(['B4', 'B3', 'B2']).median().clip(roi)
    return image

def download_image_patch(ee_image, roi_geometry, scale, output_path, filename):
    """Downloads an Earth Engine image patch as GeoTIFF."""
    try:
        url = ee_image.getDownloadURL({
            'scale': scale,
            'crs': 'EPSG:4326',
            'region': roi_geometry,
            'format': 'GEO_TIFF'
        })
        
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        os.makedirs(output_path, exist_ok=True)
        
        # Earth Engine returns a zip file containing the GeoTIFF
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            # We assume one tif inside
            for file_info in z.infolist():
                if file_info.filename.endswith('.tif'):
                    extracted_path = z.extract(file_info, path=output_path)
                    os.rename(extracted_path, os.path.join(output_path, filename))
                    return True
        return False
    except Exception as e:
        print(f"Failed to download patch: {e}")
        return False

def generate_grid(roi_bbox, grid_size_deg=0.01):
    """Generates a grid of small ROIs from a larger bounding box."""
    # roi_bbox is [minLon, minLat, maxLon, maxLat]
    min_lon, min_lat, max_lon, max_lat = roi_bbox
    
    patches = []
    lon = min_lon
    while lon < max_lon:
        lat = min_lat
        while lat < max_lat:
            # Create a small polygon
            coords = [
                [lon, lat],
                [lon + grid_size_deg, lat],
                [lon + grid_size_deg, lat + grid_size_deg],
                [lon, lat + grid_size_deg],
                [lon, lat]
            ]
            patches.append(ee.Geometry.Polygon([coords]))
            lat += grid_size_deg
        lon += grid_size_deg
    return patches


if __name__ == '__main__':
    # Define parameters
    # Example bounding box (e.g., somewhere in California or a city)
    # [minLon, minLat, maxLon, maxLat]
    BBOX = [-122.08, 37.38, -122.02, 37.44] # Silicon valley area approx
    START_DATE = '2023-01-01'
    END_DATE = '2023-12-31'
    
    DATA_DIR = './data'
    HR_DIR = os.path.join(DATA_DIR, 'hr')
    
    # 1. Initialize
    try:
        init_ee()
    except Exception as e:
        print("Initialization failed. Make sure you have run 'earthengine authenticate'")
        exit(1)
        
    print(f"Defining ROI with BBOX: {BBOX}")
    roi = ee.Geometry.BBox(*BBOX)
    
    print("Fetching Sentinel-2 Image Collection...")
    image = get_sentinel2_image(roi, START_DATE, END_DATE)
    
    print("Generating patches...")
    # 0.01 degrees is roughly 1km x 1km patch
    patches = generate_grid(BBOX, grid_size_deg=0.01)
    print(f"Generated {len(patches)} patch regions.")
    
    success_count = 0
    for i, patch_roi in enumerate(tqdm(patches, desc="Downloading Patches")):
        filename = f"patch_{i:04d}.tif"
        success = download_image_patch(image, patch_roi.getInfo()['coordinates'], scale=10, output_path=HR_DIR, filename=filename)
        if success:
            success_count += 1
            
    print(f"Successfully downloaded {success_count}/{len(patches)} high-resolution patches.")
    print("Next step: Data pairing (downsampling) to generate corresponding low-resolution patches.")
