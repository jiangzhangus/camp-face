import argparse
from functools import partial
import cv2
import os
import sys
import signal
import logging
import warnings
from pathlib import Path
from multiprocessing import Pool, cpu_count, freeze_support
import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"^pkg_resources is deprecated as an API\.",
        category=UserWarning,
        module=r"^face_recognition_models$",
    )
    import face_recognition

register_heif_opener()
HEIF_EXTENSIONS = (".heif", ".heic")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", *HEIF_EXTENSIONS)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

debug_mode_str = os.environ.get('DEBUG_MODE', '1')
DEBUG_MODE = debug_mode_str != '0'
if DEBUG_MODE:
    logger.setLevel(logging.DEBUG)

# Flag to track if user requested interruption
stop_processing = False

student_faces = []
student_labels = []
student_names = {}

def parse_args():
    parser = argparse.ArgumentParser(
        description="Find registered faces in activity photos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--match-tolerance", type=float, default=0.4, help="Maximum face distance for a match")
    parser.add_argument("--registry-dir", default="face_registry", help="Folder containing reference portraits")
    parser.add_argument("--output-dir", default="face_matched", help="Folder for matched photos")
    parser.add_argument("input_dirs", nargs="+", metavar="DIR", help="One or more input folders to scan for photos")
    return parser.parse_intermixed_args()

def signal_handler(signum, frame):
    """Handle Ctrl-C gracefully"""
    global stop_processing
    logger.warning("\n\nCtrl-C detected! Stopping processing...")
    stop_processing = True
    sys.exit(130)


def preview_image(image, face_boxes=None):
    """
    Display an RGB image with optional red face boxes.
    face_boxes is a list of tuples: (top, right, bottom, left)
    """

    cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
    logger.info("Displaying image preview. Press any key to continue...")
    logger.info(f"Image shape: {image.shape}")

    # Draw red box around detected face for preview
    preview_img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if face_boxes:
        for (top, right, bottom, left) in face_boxes:
            cv2.rectangle(preview_img, (left, top), (right, bottom), (0, 0, 255), 2)

    cv2.imshow("Preview", preview_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def reformate_image(image):
    # Resize image to 50% of original size for faster processing
    small_img = cv2.resize(image.copy(), (0, 0), fx=0.5, fy=0.5)
    return small_img


def load_rgb_image(path):
    if Path(path).suffix.lower() in HEIF_EXTENSIONS:
        try:
            with Image.open(path) as image:
                return np.array(image.convert("RGB"))
        except (OSError, ValueError, SyntaxError) as error:
            logger.error("Failed to decode %s: %s", path, error)
            return None
    return cv2.imread(path, cv2.IMREAD_COLOR_RGB)


def register_faces(students_dir):
    logger.info("Loading registered photos...")
    label_id = 0
    for filename in os.listdir(students_dir):
        logger.info(f"Processing {filename} ...")

        if not filename.lower().endswith(IMAGE_EXTENSIONS):
            logger.debug(f"Skipping {filename} as it is not an image file.")
            continue

        student_name = os.path.splitext(filename)[0]
        img_path = os.path.join(students_dir, filename)
        image = load_rgb_image(img_path)

        if image is None:
            logger.error(f"Error: Could not load image {img_path}. Skipping.")
            continue
        
        image = reformate_image(image)

        # Use HOG model (faster) instead of CNN for face detection
        face_locations = face_recognition.face_locations(image, model="hog")
        if len(face_locations) != 1:
            logger.warning(f"Warning: Detected {len(face_locations)} faces, expected exactly 1.")
            if not face_locations:
                logger.warning(f"No face found, skipping this image {img_path}.")
                continue
            else:
                logger.warning(f"Multiple faces found, skipping this image {img_path}.")
                continue
        
        face_encoding = face_recognition.face_encodings(image, face_locations)[0]
        student_faces.append(face_encoding)
        student_labels.append(label_id)
        student_names[label_id] = student_name
        label_id += 1
        logger.info(f"Registered: {student_name}")
    
    logger.info(f"\nSuccessfully registered {len(student_faces)} registered face(s)")


def compare_face(activity_image, activity_image_name, student_faces_data, student_names_data, compare_tolerance):
    """
    This function compares faces in the activity image to already known student faces
    if any match is found, return its index
    :return: a list of indexes of matching faces, empty list if no matches
    :param activity_image: pictures taken during an activity
    :param student_faces_data: list of registered student face encodings
    :param student_names_data: dictionary mapping student IDs to names
    """
    logger.debug(f"Compare_face: {activity_image_name}")

    # Use HOG model (faster) for face detection
    # No lock needed with multiprocessing - each process has its own memory
    face_locations = face_recognition.face_locations(activity_image, model="hog")
    logger.debug(f"Face locations: {face_locations}")
    
    if len(face_locations) < 1:
        logger.debug(f"No front face is detected, skipping this image {activity_image_name}.")
        return []

    logger.debug(f"{len(face_locations)} face(s) detected in {activity_image_name}")
    face_encodings = face_recognition.face_encodings(activity_image, face_locations)

    matched_indices = []  # Collect all matched face indexes
    
    # Check if we have any faces registered
    if len(student_faces_data) == 0:
        logger.warning(f"Warning: No face is registered. Cannot compare faces in {activity_image_name}")
        return []
    
    # Process each face with its corresponding location
    for face_idx, (face_encoding, (top, right, bottom, left)) in enumerate(zip(face_encodings, face_locations)):
        # Use face_distance for faster comparison than compare_faces
        face_distances = face_recognition.face_distance(student_faces_data, face_encoding)
        best_match_idx = np.argmin(face_distances)
        
        student_name = "???"
        matched = False
        
        # Check if best match is within tolerance
        if face_distances[best_match_idx] <= compare_tolerance:
            student_name = student_names_data.get(best_match_idx, "???")
            logger.info(f"Matched with {student_name} (distance: {face_distances[best_match_idx]:.3f})")
            if best_match_idx not in matched_indices:
                matched_indices.append(best_match_idx)
            matched = True
        # else:
        #   logger.debug(f"No match found (best distance: {face_distances[best_match_idx]:.3f})")
        
        # Draw rectangle and name for this specific face
        if matched or DEBUG_MODE:
            color = (255, 0, 0)  # Red in RGB.
            cv2.rectangle(activity_image, (left, top), (right, bottom), color, 2)
            # Draw text below the face
            label_y = min(bottom + 25, activity_image.shape[0] - 6)
            cv2.putText(activity_image, student_name, (max(0, left), label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    return matched_indices


def save_bgr_image(output_path, image):
    try:
        if cv2.imwrite(output_path, image):
            return True
    except cv2.error as error:
        logger.error("Failed to write %s: %s", output_path, error)
        return False
    logger.error("Failed to write %s: cv2.imwrite returned False", output_path)
    return False


def process_single_image(args, *, compare_tolerance, output_dir):
    """
    Process a single image - designed to be called in parallel
    """
    img_path, folder, filename, student_faces_data, student_names_data = args
    logger.debug(f"Processing: {filename}")
    
    # Check if user requested stop
    if stop_processing:
        return None
    
    try:
        activity_image = load_rgb_image(img_path)
        if activity_image is None:
            logger.error(f"Failed to load image: {img_path}")
            return None
            
        try:
            rgb_img = reformate_image(activity_image)
            annotated_rgb = rgb_img.copy()
            matched_indices = compare_face(annotated_rgb, filename, student_faces_data, student_names_data, compare_tolerance)
        except Exception as e:
            logger.error(f"[EXCEPTION] Error comparing faces in {img_path}: {type(e).__name__}: {e}")
            logger.exception("Full traceback:")
            return None

        output_filename = filename + ".jpg" if filename.lower().endswith(HEIF_EXTENSIONS) else filename
        if matched_indices:
            bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
            annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
            # Save image for each matched face
            saved_names = []
            for idx in matched_indices:
                student_name = student_names_data[idx]
                student_dir = os.path.join(output_dir, student_name)
                os.makedirs(student_dir, exist_ok=True)
                output_path = os.path.join(student_dir, f"{student_name}_{output_filename}")
                logger.info(f"[MATCH] Found {student_name} in {folder}/{filename}")
                if not save_bgr_image(output_path, bgr_img):
                    continue
                stem, extension = os.path.splitext(output_path)
                annotated_path = f"{stem}_{extension}"
                if not save_bgr_image(annotated_path, annotated_bgr):
                    continue
                logger.info(f"[SAVED] {output_path} and {annotated_path}")
                saved_names.append(student_name)
            if len(saved_names) != len(matched_indices):
                return None
            logger.info(f"[DONE] {filename} - matched {len(saved_names)} face(s)\n")
            return (saved_names, filename)
        else:
            logger.debug(f"[NO MATCH] {filename} - no face identified")
            if DEBUG_MODE:
                unknown_dir = os.path.join(output_dir, "_unknown")
                os.makedirs(unknown_dir, exist_ok=True)
                output_path = os.path.join(unknown_dir, output_filename)
                bgr_img = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
                if not save_bgr_image(output_path, bgr_img):
                    return None
            return (None, filename)
    except Exception as e:
        logger.error(f"[EXCEPTION] Error processing {img_path}: {type(e).__name__}: {e}")
        logger.exception("Full traceback:")
        return None


def collect_activity_images(activity_folders):
    # Collect all image paths first
    image_tasks = []
    skipped_count = 0
    failed_folders = 0
    for activity_folder in activity_folders:
        try:
            folder_files = os.listdir(activity_folder)
        except OSError as error:
            logger.error("Skipping activity folder %s: %s", activity_folder, error)
            failed_folders += 1
            continue
        logger.info(f"Scanning folder '{activity_folder}': {len(folder_files)} total files")
        
        for filename in folder_files:
            img_path = os.path.join(activity_folder, filename)
            if not filename.lower().endswith(IMAGE_EXTENSIONS) or not os.path.isfile(img_path):
                skipped_count += 1
                continue

            image_tasks.append((img_path, activity_folder, filename, student_faces, student_names))
    
    logger.info(f"Collected {len(image_tasks)} image files, skipped {skipped_count} non-image files")
    return image_tasks, skipped_count, failed_folders


def search_activity_photos(activity_folders, compare_tolerance, output_dir):
    logger.info("\nProcessing activity photos...")
    
    # Collect all image paths first
    image_tasks, skipped_count, failed_folders = collect_activity_images(activity_folders)
    logger.info(f"Total images to process: {len(image_tasks)}")
    
    # Process images in parallel using multiprocessing
    if DEBUG_MODE:
        logger.info("Debug mode is ON: Using single process for processing")
        num_processes = 1
    else:
        num_processes = cpu_count()

    logger.info(f"Using {num_processes} processes for parallel processing")
    logger.info("Press Ctrl-C to stop processing at any time...\n")
    
    try:
        with Pool(processes=num_processes) as pool:
            logger.info(f"Submitting {len(image_tasks)} tasks to pool...")
            worker = partial(process_single_image, compare_tolerance=compare_tolerance, output_dir=output_dir)
            results = pool.map(worker, image_tasks)
            logger.info(f"All {len(results)} images have been processed")
        
        # Summary
        matched_count = sum(1 for r in results if r and r[0] is not None)
        failed_count = sum(1 for r in results if r is None)
        no_match_count = sum(1 for r in results if r and r[0] is None)
        print(f"\n{'='*60}")
        print(f"PROCESSING COMPLETE!")
        print(f"{'='*60}")
        print(f"Total files found (including non-image files): {skipped_count + len(image_tasks)}")
        print(f"Total images processed: {len(image_tasks)}")
        print(f"  - Matched (with faces): {matched_count}")
        print(f"  - No match found: {no_match_count}")
        print(f"  - Failed to process: {failed_count}")
        print(f"Activity folders skipped due to errors: {failed_folders}")
        return 1 if failed_count or failed_folders else 0
    except KeyboardInterrupt:
        logger.warning("\n\nProcessing interrupted by user.")
        raise
    except Exception as e:
        logger.error(f"FATAL: Exception in search_activity_photos: {type(e).__name__}: {e}")
        logger.exception("Full traceback:")
        raise

if __name__ == "__main__":
    freeze_support()
    # Register signal handler for Ctrl-C
    signal.signal(signal.SIGINT, signal_handler)
    try:
        args = parse_args()
        activity_folders = list(dict.fromkeys(args.input_dirs))
        os.makedirs(args.output_dir, exist_ok=True)

        logger.info(f"\nActivity folders to process: {activity_folders}")
        logger.info(f"Available CPU cores: {os.cpu_count()}")
        
        register_faces(args.registry_dir)

        # Check if any faces were registered
        if len(student_faces) == 0:
            logger.error("ERROR: No faces were registered. Please check:")
            logger.error(f"  1. The '{args.registry_dir}' folder exists and contains images")
            logger.error("  2. The images have clear frontal faces")
            logger.error("  3. Each image contains exactly one face")
            sys.exit(-1)

        sys.exit(search_activity_photos(activity_folders, args.match_tolerance, args.output_dir))

    except KeyboardInterrupt:
        logger.warning("\n\nProgram terminated by user.")
        sys.exit(130)

    except Exception as e:
        logger.error(f"FATAL: Unhandled exception in main: {type(e).__name__}: {e}")
        logger.exception("Full traceback:")
        sys.exit(1)

