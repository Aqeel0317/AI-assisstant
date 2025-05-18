import os
import uuid
import json
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
import logging
import traceback # For detailed error logging

from flask import Flask, request, jsonify, send_from_directory, abort, render_template, url_for, redirect
from PIL import Image
import pdfplumber
import google.generativeai as genai
from transformers import BlipProcessor, BlipForConditionalGeneration
from huggingface_hub import HfFolder  # For Hugging Face token
import torch
import networkx as nx
from pyvis.network import Network

# --- 1. CONFIGURATION ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'outputs')
TEMPLATE_FOLDER = os.path.join(BASE_DIR, 'templates')


os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# --- API Keys & Tokens ---
# Replace with your actual Gemini API Key
GEMINI_API_KEY = "AIzaSyCarDqHPIMgg-tCGx9itHkU5zCQ9Zxtsg8"  # <<< IMPORTANT: SET YOUR API KEY HERE
# Optional: Set your Hugging Face Access Token if needed (e.g., for private models or higher rate limits)
# You can also set this as an environment variable: HUGGING_FACE_HUB_TOKEN
HF_ACCESS_TOKEN = "EAAJuOGZAUSpwBOZBrRHIbPiZB2NFEmNdvPRyXNevVbJlAtc3VynX7M9HPEsIdJ5hIaiJ4zRyXw1fBW9L75MaWHye2OuEPYVoskypsMM9Q9YKEZBCkVTfCYkVAmZBpwmwvDyH4soj1NQSZCn31F9Oy5Gz8VNEo8zhapZACRHhQJC7WNrAyR0eQazD50zkIU73KX3RDPXuNg4irN6bUgw6dRgZBBfylS4ZD"  # <<< OPTIONAL: SET YOUR HF TOKEN HERE or None

# Hugging Face Model Configuration
HF_MODEL_NAME = 'Salesforce/blip-image-captioning-base'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
    logger.warning("GEMINI_API_KEY is not set. Please replace 'YOUR_GEMINI_API_KEY' with your actual key.")
if HF_ACCESS_TOKEN == "YOUR_HF_ACCESS_TOKEN":
    logger.info("HF_ACCESS_TOKEN is using placeholder. Set it if you need to access private models or have rate limit concerns.")
    HF_ACCESS_TOKEN = None # Default to None if placeholder is used

# --- 2. GLOBAL INITIALIZATIONS ---
app = Flask(__name__, template_folder=TEMPLATE_FOLDER)
# For flash messages, sessions etc.
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['SECRET_KEY'] = os.urandom(24) # For flash messages, sessions etc.

# Add these configuration values:
app.config['SERVER_NAME'] = '127.0.0.1:5000' # Or the host/port you run on
app.config['PREFERRED_URL_SCHEME'] = 'http'
executor = ThreadPoolExecutor(max_workers=4)
jobs_db = {} # In-memory "database"

# --- Hugging Face Model Setup ---
hf_processor = None
hf_model = None
try:
    logger.info(f"Loading Hugging Face processor: {HF_MODEL_NAME}...")
    # Pass token if provided and model is not public or to ensure higher rate limits
    hf_processor = BlipProcessor.from_pretrained(HF_MODEL_NAME, token=HF_ACCESS_TOKEN)
    logger.info(f"Loading Hugging Face model: {HF_MODEL_NAME} to {DEVICE}...")
    hf_model = BlipForConditionalGeneration.from_pretrained(HF_MODEL_NAME, token=HF_ACCESS_TOKEN).to(DEVICE)
    logger.info("Hugging Face model loaded successfully.")
except Exception as e:
    logger.error(f"Error loading Hugging Face model: {e}. Image captioning will be disabled.")
    logger.error(traceback.format_exc())


# --- Gemini API Setup ---
gemini_model = None
try:
    if GEMINI_API_KEY and GEMINI_API_KEY != "YOUR_GEMINI_API_KEY":
        genai.configure(api_key=GEMINI_API_KEY)
        gemini_model = genai.GenerativeModel('gemini-2.0-flash')
        logger.info("Gemini API configured successfully.")
    else:
        logger.warning("Gemini API key not set or is placeholder. AI analysis will be disabled.")
except Exception as e:
    logger.error(f"Error configuring Gemini API: {e}. AI analysis will be disabled.")
    logger.error(traceback.format_exc())

# --- 3. HELPER FUNCTIONS ---

def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- Page {page_num + 1} ---\n{page_text}"
        return text
    except Exception as e:
        logger.error(f"Error extracting text from PDF {pdf_path}: {e}")
        return None

def extract_images_from_pdf(pdf_path, job_id):
    """Extracts images and saves them to the job's output directory.
    Returns a dictionary of {figure_key: relative_web_path}"""
    image_paths_relative = {}
    job_output_dir_abs = os.path.join(app.config['OUTPUT_FOLDER'], job_id)
    os.makedirs(job_output_dir_abs, exist_ok=True)
    try:
        with pdfplumber.open(pdf_path) as pdf:
            image_counter = 0
            for page_num, page in enumerate(pdf.pages):
                for img_obj in page.images: # pdfplumber's image objects
                    image_counter += 1
                    try:
                        # Reconstruct image using pdfplumber's capabilities
                        x0, top, x1, bottom = img_obj["x0"], img_obj["top"], img_obj["x1"], img_obj["bottom"]
                        # Crop the page to the image's bounding box
                        cropped_page = page.crop((x0, top, x1, bottom))
                        # Convert the cropped part to a PIL Image
                        pil_image = cropped_page.to_image(resolution=150) # Adjust resolution as needed

                        img_filename = f"page_{page_num + 1}_img_{image_counter}.png"
                        img_abs_path = os.path.join(job_output_dir_abs, img_filename)
                        pil_image.save(img_abs_path, "PNG")
                        
                        # Relative path for web access (job_id/filename.png)
                        image_paths_relative[f"figure_{image_counter}"] = os.path.join(job_id, img_filename)
                    except Exception as e_img:
                        logger.warning(f"Could not extract or save image {image_counter} on page {page_num + 1} from PDF {pdf_path}: {e_img}")
        return image_paths_relative
    except Exception as e:
        logger.error(f"Error extracting images from PDF {pdf_path}: {e}")
        return {}

def generate_image_caption(image_abs_path):
    if not hf_processor or not hf_model:
        return "Image captioning model not available."
    try:
        raw_image = Image.open(image_abs_path).convert('RGB')
        inputs = hf_processor(raw_image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
             out = hf_model.generate(**inputs, max_new_tokens=75, num_beams=4, early_stopping=True) # Added generation params
        caption = hf_processor.decode(out[0], skip_special_tokens=True)
        return caption.strip()
    except Exception as e:
        logger.error(f"Error generating caption for {image_abs_path}: {e}")
        return "Error generating caption."

def call_gemini_api(prompt_text, is_json_output=False):
    if not gemini_model:
        return "Gemini API model not available or API key not set."
    try:
        generation_config_args = {
            "temperature": 0.6, # Slightly lower for more factual
            "top_p": 0.95,
            "top_k": 40
        }
        if is_json_output:
            generation_config_args["response_mime_type"] = "application/json"
            # Ensure prompt clearly asks for JSON, even with mime_type
            prompt_text += "\n\nIMPORTANT: Your entire response MUST be a single, valid JSON object. Do not include any text outside of the JSON structure, such as '```json' or '```'."


        generation_config = genai.types.GenerationConfig(**generation_config_args)
        response = gemini_model.generate_content(prompt_text, generation_config=generation_config)
        
        if is_json_output:
            try:
                json_text = response.text
                # Minimal cleaning, assuming mime_type works as expected
                json_text = json_text.strip()
                if json_text.startswith("```json"): # Defensive cleaning
                    json_text = json_text[7:-3].strip()
                elif json_text.startswith("```"):
                     json_text = json_text[3:-3].strip()
                return json.loads(json_text)
            except (json.JSONDecodeError, AttributeError, TypeError) as e_json:
                raw_resp_text = response.text if hasattr(response, 'text') else str(response)
                logger.error(f"Error: Gemini response was not valid JSON. Error: {e_json}. Raw response: {raw_resp_text}")
                return {"error": "Failed to parse Gemini JSON response", "raw_response": raw_resp_text}
        else:
            return response.text
    except Exception as e:
        logger.error(f"Error calling Gemini API: {e}")
        logger.error(traceback.format_exc())
        return f"Error from Gemini API: {str(e)}"

def generate_concept_map_data(paper_text_with_captions):
    prompt = f"""
    Analyze the following research paper content. Identify up to 15 key concepts/entities and their most significant relationships.
    Return your response as a single, valid JSON object with two keys:
    1.  "concepts": A list of strings, where each string is a unique key concept or entity.
    2.  "relationships": A list of objects. Each object must have three string keys: "source" (a concept from your "concepts" list), "target" (another concept from your "concepts" list), and "label" (a concise description of their relationship, e.g., "influences", "developed by", "part of").

    Example JSON structure:
    {{
      "concepts": ["Machine Learning", "Deep Neural Networks", "Image Recognition", "Convolutional Neural Networks"],
      "relationships": [
        {{"source": "Machine Learning", "target": "Deep Neural Networks", "label": "includes"}},
        {{"source": "Deep Neural Networks", "target": "Image Recognition", "label": "applied to"}},
        {{"source": "Convolutional Neural Networks", "target": "Image Recognition", "label": "excels at"}},
        {{"source": "Deep Neural Networks", "target": "Convolutional Neural Networks", "label": "is a type of"}}
      ]
    }}

    Focus on the most central ideas and connections. Ensure "source" and "target" in relationships exactly match strings in the "concepts" list.

    Paper Content:
    {paper_text_with_captions}
    """
    return call_gemini_api(prompt, is_json_output=True)

def create_concept_map_html(concepts_data, output_html_abs_path):
    if not isinstance(concepts_data, dict) or "concepts" not in concepts_data or "relationships" not in concepts_data:
        logger.warning(f"Invalid concepts_data for map: {concepts_data}")
        with open(output_html_abs_path, 'w', encoding='utf-8') as f:
            f.write("<html><body style='font-family: sans-serif; padding: 20px;'><h2>Concept Map Error</h2><p>Could not generate concept map due to invalid or missing input data from the AI model.</p></body></html>")
        return False

    concepts = concepts_data.get("concepts", [])
    relationships = concepts_data.get("relationships", [])

    if not concepts:
        logger.info("No concepts found to build the map.")
        with open(output_html_abs_path, 'w', encoding='utf-8') as f:
            f.write("<html><body style='font-family: sans-serif; padding: 20px;'><h2>Concept Map</h2><p>No concepts were extracted from the document to build a map.</p></body></html>")
        return False

    net = Network(notebook=False, height="800px", width="100%", cdn_resources='remote', directed=True, select_menu=True, filter_menu=True, bgcolor="#222222", font_color="white")
    
    valid_nodes = set()
    for concept_item in concepts:
        if isinstance(concept_item, str) and concept_item:
            net.add_node(concept_item, label=concept_item, title=concept_item, shape='dot', size=15, color={'border': '#4CAF50', 'background': '#81C784'})
            valid_nodes.add(concept_item)
        # Can extend for dict based concept_item if needed

    for rel in relationships:
        source = rel.get("source")
        target = rel.get("target")
        label = rel.get("label", "")
        if source in valid_nodes and target in valid_nodes and source != target :
            net.add_edge(source, target, label=label, title=f"{source} {label} {target}", arrows="to", color="#888888", font={'color':'#D3D3D3', 'size':10, 'strokeWidth':0})
        else:
            logger.warning(f"Skipping relationship due to invalid/missing node or self-loop: '{source}' -> '{target}'")
    
    options_str = """
    {
      "nodes": {
        "font": {
          "size": 14,
          "face": "Tahoma",
          "color": "#FFFFFF"
        },
        "borderWidthSelected": 3
      },
      "edges": {
        "width": 1,
        "smooth": {
          "type": "dynamic"
        },
        "font": {
          "align": "middle"
        }
      },
      "interaction": {
        "hover": true,
        "navigationButtons": true,
        "keyboard": {
          "enabled": true
        },
        "tooltipDelay": 200
      },
      "physics": {
        "enabled": true,
        "barnesHut": {
          "gravitationalConstant": -2000,
          "centralGravity": 0.1,
          "springLength": 150,
          "springConstant": 0.02,
          "damping": 0.09,
          "avoidOverlap": 0.1
        },
        "maxVelocity": 50,
        "minVelocity": 0.5,
        "solver": "barnesHut",
        "timestep": 0.5,
        "stabilization": {
          "enabled": true,
          "iterations": 1000,
          "updateInterval": 25,
          "onlyDynamicEdges": false,
          "fit": true
        }
      },
      "layout": {
        "hierarchical": false
      }
    }
    """
    net.set_options(options_str)
    # net.show_buttons(filter_=['physics', 'layout', 'interaction', 'nodes', 'edges']) # Already part of default options with select_menu=True
    try:
        net.save_graph(output_html_abs_path)
        return True
    except Exception as e:
        logger.error(f"Error saving concept map HTML: {e}")
        with open(output_html_abs_path, 'w', encoding='utf-8') as f:
            f.write(f"<html><body>Error generating concept map visualization: {e}</body></html>")
        return False

# --- 4. MAIN PROCESSING FUNCTION (executed in background thread) ---
# --- 4. MAIN PROCESSING FUNCTION (executed in background thread) ---
def process_paper_task(job_id, pdf_path_abs):
    jobs_db[job_id]["status"] = "PROCESSING"
    jobs_db[job_id]["progress"] = 10 # Initial progress
    results = {"job_id": job_id}
    job_output_dir_abs = os.path.join(app.config['OUTPUT_FOLDER'], job_id)

    # Manually push the application context for operations requiring it
    with app.app_context():
        try:
            logger.info(f"[{job_id}] Starting processing for: {pdf_path_abs}")

            logger.info(f"[{job_id}] Extracting text...")
            paper_text = extract_text_from_pdf(pdf_path_abs)
            if not paper_text:
                raise ValueError("Failed to extract text from PDF.")
            jobs_db[job_id]["paper_text"] = paper_text
            results["text_extraction_status"] = "Completed"
            jobs_db[job_id]["progress"] = 20
            logger.info(f"[{job_id}] Text extraction complete.")

            logger.info(f"[{job_id}] Extracting images...")
            # extract_images_from_pdf now takes job_id to construct output_dir_abs internally
            extracted_image_web_paths = extract_images_from_pdf(pdf_path_abs, job_id)
            results["image_extraction_status"] = "Completed"
            results["extracted_images_count"] = len(extracted_image_web_paths)
            jobs_db[job_id]["progress"] = 30
            logger.info(f"[{job_id}] Image extraction complete. Found {len(extracted_image_web_paths)} images.")

            logger.info(f"[{job_id}] Generating image captions...")
            image_captions_for_results = {} # Stores {figure_key: {web_path: "...", caption: "..."}}
            full_context_for_gemini = paper_text

            if hf_model and hf_processor:
                captions_for_gemini_context = "\n\n--- Image Descriptions ---\n"
                for fig_key, img_relative_path in extracted_image_web_paths.items():
                    img_abs_path = os.path.join(app.config['OUTPUT_FOLDER'], img_relative_path) # Reconstruct abs path
                    caption = generate_image_caption(img_abs_path)
                    # Add _external=False here:
                    web_path_for_template = url_for('serve_output_file', job_id=job_id, filename=os.path.basename(img_relative_path), _external=False)
                    image_captions_for_results[fig_key] = {"web_path": web_path_for_template, "caption": caption}
                    captions_for_gemini_context += f"- {fig_key.replace('_', ' ').capitalize()}: {caption}\n"
                if extracted_image_web_paths: # Only add if there were images
                    full_context_for_gemini += captions_for_gemini_context

            jobs_db[job_id]["image_captions"] = image_captions_for_results # For Q&A and results page
            results["image_captions"] = image_captions_for_results
            results["image_captioning_status"] = "Completed" if hf_model else "Skipped (model not loaded)"
            jobs_db[job_id]["progress"] = 50
            logger.info(f"[{job_id}] Image captioning complete.")

            if gemini_model:
                logger.info(f"[{job_id}] Calling Gemini for summarization...")
                summary_prompt = f"Provide a concise academic summary (around 250-350 words) of the following research paper content. Focus on objectives, methods, key findings, and conclusions.\n\n{full_context_for_gemini}"
                results["summary"] = call_gemini_api(summary_prompt)
                jobs_db[job_id]["progress"] = 60

                logger.info(f"[{job_id}] Calling Gemini for key information extraction...")
                key_info_prompt = f"""
                Extract key information from the research paper content.
                Return a single, valid JSON object with these keys: "title" (string), "authors" (list of strings), "objective" (string), "methodology_summary" (string), "key_findings" (list of strings, each a distinct finding), "datasets_used" (list of strings), "tools_software" (list of strings), "limitations" (list of strings), "future_work_suggestions" (list of strings).
                If information for a field is not present, use an empty list for lists, or "N/A" or an empty string for strings.

                Paper Content:
                {full_context_for_gemini}
                """
                results["key_information"] = call_gemini_api(key_info_prompt, is_json_output=True)
                jobs_db[job_id]["progress"] = 70

                logger.info(f"[{job_id}] Calling Gemini for research insights...")
                insights_prompt = f"Based on the paper, identify 3-5 key research insights or novel contributions. Also, briefly discuss the broader implications or potential impact of this research.\n\n{full_context_for_gemini}"
                results["research_insights"] = call_gemini_api(insights_prompt)
                jobs_db[job_id]["progress"] = 80

                logger.info(f"[{job_id}] Calling Gemini for hypothesis generation...")
                hypothesis_prompt = f"Given the findings and limitations of this paper, suggest 2-3 novel and testable research hypotheses that could extend this work or explore related areas.\n\n{full_context_for_gemini}"
                results["hypotheses_suggestions"] = call_gemini_api(hypothesis_prompt)
                jobs_db[job_id]["progress"] = 90

                logger.info(f"[{job_id}] Calling Gemini for concept map data...")
                concept_data = generate_concept_map_data(full_context_for_gemini)
                results["concept_map_raw_data"] = concept_data
                results["gemini_analysis_status"] = "Completed"
            else:
                results["gemini_analysis_status"] = "Skipped (Gemini model not available)"
                # Populate with error messages
                for key in ["summary", "key_information", "research_insights", "hypotheses_suggestions", "concept_map_raw_data"]:
                    results[key] = "Gemini analysis skipped." if key != "key_information" else {"error": "Gemini analysis skipped."}


            logger.info(f"[{job_id}] Generating concept map HTML...")
            concept_map_filename = f"concept_map.html" # Simpler name
            concept_map_abs_path = os.path.join(job_output_dir_abs, concept_map_filename)

            if isinstance(results.get("concept_map_raw_data"), dict) and gemini_model:
                map_created = create_concept_map_html(results["concept_map_raw_data"], concept_map_abs_path)
                if map_created:
                    # Add _external=False here:
                    results["concept_map_html_path"] = url_for('serve_output_file', job_id=job_id, filename=concept_map_filename, _external=False)
                    results["concept_map_status"] = "Completed"
                else:
                    results["concept_map_status"] = "Failed to create map visualization from data."
            else:
                results["concept_map_status"] = "Skipped (no valid data or Gemini model not available)"
                create_concept_map_html({}, concept_map_abs_path) # Create empty/error map
                # Add _external=False here:
                results["concept_map_html_path"] = url_for('serve_output_file', job_id=job_id, filename=concept_map_filename, _external=False)


            jobs_db[job_id]["data"] = results
            jobs_db[job_id]["status"] = "COMPLETED"
            jobs_db[job_id]["progress"] = 100
            logger.info(f"[{job_id}] Processing COMPLETED.")

        except Exception as e:
            logger.error(f"Error processing job {job_id}: {e}")
            logger.error(traceback.format_exc())
            jobs_db[job_id]["status"] = "FAILED"
            jobs_db[job_id]["error"] = str(e)
            jobs_db[job_id]["data"] = results # Store partial results
        finally:
            # The 'with' statement automatically pops the context
            pass

# --- 5. FLASK ROUTES ---
@app.route('/', methods=['GET'])
def index_page():
    return render_template('index1.html', recent_jobs=list(jobs_db.items())[-5:]) # Show last 5 jobs

@app.route('/upload', methods=['POST'])
def upload_paper_route():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400 # Or redirect with flash message
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    if file and file.filename.endswith('.pdf'):
        job_id = str(uuid.uuid4())
        # Sanitize filename if needed, for now using job_id to ensure uniqueness
        pdf_filename = f"{job_id}_orig_{file.filename}"
        pdf_path_abs = os.path.join(app.config['UPLOAD_FOLDER'], pdf_filename)
        file.save(pdf_path_abs)

        jobs_db[job_id] = {
            "status": "PENDING", "progress": 0, "data": {}, "error": None, 
            "pdf_path": pdf_path_abs, "original_filename": file.filename,
            "paper_text": "", "image_captions": {}
        }
        
        executor.submit(process_paper_task, job_id, pdf_path_abs)
        logger.info(f"Job {job_id} created for {file.filename}. Processing initiated.")
        return redirect(url_for('job_status_page', job_id=job_id))
    else:
        # Add flash message for web UI
        return jsonify({"error": "Invalid file type, only PDF allowed"}), 400

@app.route('/job/<job_id>', methods=['GET'])
def job_status_page(job_id):
    job = jobs_db.get(job_id)
    if not job:
        abort(404, description="Job ID not found")
    return render_template('job_status.html', job=job, job_id=job_id,
                           # For AJAX updates or direct links
                           status_api_url=url_for('get_job_status_api', job_id=job_id),
                           results_page_url=url_for('results_page', job_id=job_id) if job['status'] == 'COMPLETED' else None)


@app.route('/api/job/<job_id>/status', methods=['GET'])
def get_job_status_api(job_id):
    job = jobs_db.get(job_id)
    if not job:
        return jsonify({"error": "Job ID not found"}), 404
    return jsonify({
        "job_id": job_id, 
        "status": job["status"], 
        "progress": job.get("progress", 0),
        "error": job.get("error"),
        "original_filename": job.get("original_filename", "N/A")
    })

@app.route('/job/<job_id>/results', methods=['GET'])
def results_page(job_id):
    job = jobs_db.get(job_id)
    if not job:
        abort(404, description="Job ID not found")
    if job["status"] != "COMPLETED":
        # Could redirect to status page or show a "not ready" message
        return redirect(url_for('job_status_page', job_id=job_id))
    
    # Make sure key_information is a dict, even if it's an error dict from Gemini
    key_info = job["data"].get("key_information", {})
    if not isinstance(key_info, dict):
        key_info = {"error": "Key information format error or not available.", "raw": key_info}

    return render_template('results.html', job=job, job_id=job_id, results_data=job["data"], key_information=key_info)


@app.route('/api/job/<job_id>/results_json', methods=['GET'])
def get_job_results_json_api(job_id):
    job = jobs_db.get(job_id)
    if not job:
        return jsonify({"error": "Job ID not found"}), 404
    if job["status"] == "COMPLETED":
        return jsonify(job["data"])
    elif job["status"] == "FAILED":
        return jsonify({"job_id": job_id, "status": "FAILED", "error": job.get("error"), "partial_data": job.get("data")}), 500
    else:
        return jsonify({"job_id": job_id, "status": job["status"], "message": "Processing not yet complete."}), 202


@app.route('/outputs/<job_id>/<path:filename>', methods=['GET'])
def serve_output_file(job_id, filename):
    job_output_dir = os.path.join(app.config['OUTPUT_FOLDER'], job_id)
    if not os.path.exists(os.path.join(job_output_dir, filename)):
         # Try serving a placeholder if the actual file is missing, e.g., for concept maps
        if filename == "concept_map.html":
            placeholder_map_path = os.path.join(app.config['OUTPUT_FOLDER'], "placeholder_error_map.html")
            if not os.path.exists(placeholder_map_path):
                with open(placeholder_map_path, 'w', encoding='utf-8') as f_placeholder:
                    f_placeholder.write("<html><body style='font-family: sans-serif; padding: 20px;'><h2>Concept Map Not Available</h2><p>The concept map for this job could not be generated or found.</p></body></html>")
            return send_from_directory(app.config['OUTPUT_FOLDER'], "placeholder_error_map.html")
        abort(404, description=f"File '{filename}' not found for job '{job_id}'.")
    return send_from_directory(job_output_dir, filename)


@app.route('/api/job/<job_id>/query', methods=['POST'])
def query_paper_api(job_id):
    job = jobs_db.get(job_id)
    if not job: return jsonify({"error": "Job ID not found"}), 404
    if job["status"] not in ["COMPLETED", "FAILED"]: # Allow query if text is available
        return jsonify({"message": "Paper processing not complete enough to query.", "status": job["status"]}), 400
    if not job.get("paper_text"):
        return jsonify({"error": "Paper text not available for this job."}), 500
    if not gemini_model:
        return jsonify({"error": "Gemini API model not available for querying."}), 503

    data = request.get_json()
    if not data or "question" not in data:
        return jsonify({"error": "Missing 'question' in request body"}), 400
    
    user_question = data["question"]
    context = job["paper_text"]
    if job.get("image_captions"): # Use the stored captions
        context += "\n\n--- Image Descriptions ---\n"
        for fig_key, cap_data in job["image_captions"].items():
            context += f"- {fig_key.replace('_', ' ').capitalize()}: {cap_data['caption']}\n"
            
    prompt = f"""
    Based on the provided research paper text and image descriptions, answer the following question.
    If the information is not found in the text, clearly state that. Be concise and direct.

    Question: {user_question}

    Paper Content:
    {context}
    """
    answer = call_gemini_api(prompt)
    return jsonify({"job_id": job_id, "question": user_question, "answer": answer})

# --- 6. RUN FLASK APP ---
if __name__ == '__main__':
    logger.info("Starting Flask app...")
    logger.info(f"GEMINI_API_KEY set: {'Yes' if GEMINI_API_KEY and GEMINI_API_KEY != 'YOUR_GEMINI_API_KEY' else 'No (Placeholder used - AI features will be disabled)'}")
    logger.info(f"HF_ACCESS_TOKEN set: {'Yes' if HF_ACCESS_TOKEN else 'No (Not set or using placeholder)'}")
    logger.info(f"Hugging Face model loaded: {'Yes' if hf_model else 'No'}")
    logger.info(f"Gemini model loaded: {'Yes' if gemini_model else 'No'}")
    logger.info(f"Torch CUDA available: {torch.cuda.is_available()}, Using device: {DEVICE}")
    logger.info(f"Uploads will be saved to: {UPLOAD_FOLDER}")
    logger.info(f"Outputs (images, maps) will be saved to: {OUTPUT_FOLDER}")
    logger.info(f"Templates will be loaded from: {TEMPLATE_FOLDER}")
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False) # debug=False for production
