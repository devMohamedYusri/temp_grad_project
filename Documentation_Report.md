# System Architecture & Technical Documentation Report: Multi-Search AI Platform

**Executive Note to Medical & Faculty Review Board:**
This document provides a comprehensive technical audit of the "Multi-Search" platform. Please note at the outset that this system is engineered exclusively for **interior design, spatial visualization, and e-commerce furniture sourcing**. A rigorous audit of the codebase confirms that **this platform contains absolutely no medical, clinical, or patient-care logic**. It does not process Protected Health Information (PHI) or interface with clinical diagnostic tools. The word "clinical" only appears in the software as a parameter to instruct the AI *not* to make a room look like a hospital environment. For the purposes of this academic review, the system is documented objectively to demonstrate the application of advanced Machine Learning (ML) pipelines, acknowledging its clinical non-applicability in the respective sections.

---

## 1. Project Overview

> **"image here please and one cup of tea"**
> *An executive-level infographic illustrating the product lifecycle: a user uploads a standard photo of an empty or outdated room (left), the AI processes and detects spatial elements (center), and outputs a photorealistic redesigned room alongside direct e-commerce links to purchase the detected physical furniture (right).*

The Multi-Search system is an advanced Artificial Intelligence (AI) API backend designed to transform interior spaces. The core problem it solves is the friction between visualizing a new interior design and actively executing it. The target users are interior designers, homeowners, and real estate professionals. By leveraging deep learning, the system allows users to upload plain photographs of rooms and utilizes Generative AI to completely redesign the room based on designated styles (e.g., Bohemian, Coastal, Mid-Century Modern). Furthermore, it identifies individual pieces of furniture within the imagery and algorithmically scrapes the internet to source exact or highly comparable products for immediate purchase.

## 2. System Architecture

> **"image here please and one cup of tea"**
> *A high-level software architecture diagram showing the FastAPI Gateway receiving requests, routing them to the Core Services layer (Intelligence, Generation, Detection, Sourcing), interacting with the SQLite Task Database for job management, and executing deep learning models (YOLO, Stable Diffusion XL) hosted on the GPU Hardware Layer.*

The project follows a modern, headless, asynchronous micro-architecture deployed via Docker. The infrastructure is distinctly divided into logical layers:

*   **API/Routing Layer (`src/api/`):** Utilizes FastAPI to expose RESTful endpoints. It governs initial payload validation and request routing.
*   **Core Logic & Hardware Management (`src/core/`):** Manages essential backend infrastructure. This includes singleton Database management, LLM remote/local client routing, and the `ModelManager`, which strategically allocates heavy Artificial Neural Networks to constrained Graphical Processing Unit (GPU) memory without fragmentation.
*   **Service Layer (`src/services/`):** Contains the highly specialized business logic nodes. This layer houses the individual scripts responsible for computer vision, generative rendering, internet aggregation, and web scraping.
*   **Weight Repository (`weights/`):** Stores the massive binary files representing "learned" AI knowledge. This includes base vision models and modular "LoRA" (Low-Rank Adaptation) files dictating unique interior aesthetics.

## 3. Tech Stack

> **"image here please and one cup of tea"**
> *A categorized technology stack diagram using vendor logos. Categories should include: Web Frameworks (FastAPI), Databases (SQLite3), AI/ML Base (PyTorch, Diffusers), Vision Models (YOLOv8, CLIP), LLMs (LangChain, Ollama), and Web Scraping (Playwright).*

The system utilizes a bleeding-edge Python 3.13 backend environment optimized for heavy machine learning interference.

*   **FastAPI & Uvicorn:** Chosen for high-throughput, asynchronous web request handling.
*   **PyTorch & HuggingFace Diffusers:** The foundational deep learning libraries powering the core generative image models. Essential for tensor math and GPU calculation.
*   **Ultralytics YOLOv8:** Real-time object detection architecture used specifically to draw boundaries around furniture items.
*   **OpenAI CLIP:** A Vision Transformer used to mathematically compare images against text or other images, ensuring sourced physical products visually match AI-generated concepts.
*   **LangChain & Ollama:** Orchestrates Large Language Models (both local and via Gemini Cloud) to "understand" and refine human text prompts intelligently.
*   **SQLite3:** A lightweight disk-based database utilized as a persistent queuing mechanism for tasks that outlive standard HTTP request lifecycles.
*   **Playwright & Scrapling:** Headless browser automation frameworks utilized to scrape live product pricing and availability from internet retailer schemas.

## 4. Features & Functionalities

*   **Generative Room Redesign:** Users supply a baseline photograph of a room and a target style. The system locks the geometric architecture of the room but modifies surfaces, lighting, and décor via Stable Diffusion XL and custom LoRA adapter injections.
*   **From-Scratch Generation & Inpainting:** The system can synthesize entirely new rooms from text descriptions alone. Additionally, users can "mask" specific areas of a photo (inpainting) to have the AI seamlessly insert or remove isolated items (like a couch) without altering the rest of the image.
*   **Intelligent Object Detection & Bounding:** Employs computer vision algorithms to independently identify distinct pieces of furniture (chairs, lamps, tables) within dense spatial environments and digitally "crop" them.
*   **Automated Retail Sourcing:** When a piece of furniture is identified, the system utilizes Visual Search APIs combined with headless scraping agents to find identical or comparable physical items for sale online, extracting the cost and retail link.
*   **Visual Similarity Aggregation:** Results returned from web scrapers are filtered through a local CLIP neural network to grade and rank retail items based on their visual similarity to the originally detected item.

## 5. Data Flow

> **"image here please and one cup of tea"**
> *A flowchart mapping the synchronous client interaction versus the asynchronous server processing. The flow should show the Client sending an image, receiving an immediate UUID, the Background Worker spinning up the PyTorch pipeline, writing results to the Database, and the Client periodically polling for the final image artifact.*

Because deep learning image generation requires significant compute time (often 10–30 seconds), the system utilizes an asynchronous worker data flow.

1.  **Ingestion:** An image payload arrives via a `POST` request.
2.  **Dispatch & Queue:** The API layer assigns the request a unique tracking UUID, writes an initial "queued" record to the SQLite Database, and immediately returns the UUID to the user offloading the heavy work to a background thread.
3.  **Intelligence Vetting:** The LLM evaluates the prompt, sanitizes inputs, applies negative prompts (e.g., ensuring realistic outputs), and locks the parameters.
4.  **Generative AI Pipeline:** Processing flows into the GPU. The `ModelManager` shifts active models into memory. The image is rendered and exported as a local file or pushed to Cloudinary servers.
5.  **Reconciliation:** The worker script updates the SQLite database with the localized path of the completed asset and changes the task status to "completed."
6.  **Retrieval:** The client application, which has been polling the server using the task UUID, detects the completed state and downloads the finalized image data.

## 6. Database & Data Models

The system employs a heavily abstracted, lightweight SQLite repository primarily utilized for asynchronous task tracking rather than complex relational data storage. 

**Table Structure (`tasks`):**
*   `id` (Primary Key): Unique UUID string given to an individual transaction.
*   `type`: Identifies the computational route required (e.g., "redesign", "scratch", "inpaint", "batch_sourcing").
*   `status`: The operational state variable: "queued", "processing", "completed", or "failed".
*   `created_at` / `updated_at`: Standard timestamp bookkeeping.
*   `input_image_path` / `output_image_path`: Location pointers for large binary image files (reducing database bloat).
*   `refined_prompt` & `negative_prompt`: The strict textual data passed directly into the Generative AI.
*   `metadata`: A JSON dump containing unstructured peripheral payload data, mathematical arrays, matching dictionaries, and aspect ratios.

## 7. APIs & Endpoints

> **"image here please and one cup of tea"**
> *A clean, tabulated summary graphic showing the API request map. The left column lists the endpoint path (e.g., `/generate/redesign`), the center column displays the required JSON payload (image_url, style), and the right column shows the expected JSON output format containing the task UUID.*

The infrastructure utilizes RESTful endpoints utilizing standard POST/GET methodology. All input and output signatures are rigorously validated using Pydantic schemas.

*   `GET /health`: Diagnostic probe returning uptime, LLM connectivity, and GPU hardware status.
*   `POST /generate/redesign`: Accepts a `RedesignRequest` (Image URL + target aesthetic Style). Returns a Task UUID.
*   `POST /generate/scratch`: Accepts a `ScratchRequest` (Text Prompt, Style, Room type, Aspect Ratio). Returns a Task UUID.
*   `POST /generate/inpaint`: Accepts an `InpaintRequest` (Image URL + Mask URL + Text Prompt).
*   `POST /analyze/detect`: Real-time synchronous visual analysis. Accepts an image and immediately returns an array of `FurnitureItem` coordinate bounds.
*   `POST /source/image`: Advanced background pipeline combining Detection and web scraping. Returns a Task UUID.
*   `GET /tasks/{task_id}`: The client polling endpoint. Returns exact JSON status maps strings and resulting image URIs.
*   `GET /download/{filename}`: Binary file server to pull generated imagery.

## 8. Medical/Clinical Logic

**Medical/Clinical Relevance: NONE** 

As stated in the executive summary, there are no medical algorithms, diagnostic scoring systems, patient triage rules, or clinical decision logic implemented within this repository. 

**Analogous Machine Learning Implementation:**
While completely non-clinical, the underlying logic structures closely mirror the technology used in advanced medical imaging architectures:
*   **Object Detection (`DetectionService`):** Functions similarly to tumor anomaly detection models applied over radiographic imagery. The system draws bounding boxes around items of interest derived from learned weights.
*   **Inpainting & Generative Rendering (`GenerationService`):** Utilizes algorithms analogous to those used in resolving MRI artifacts or synthesizing missing dimensional data in 3D scans. 
*   **Semantic Segmentation (CLIP / Similarity Metrics):** Relies on high-dimensional vector spaces to classify elements based on text proximity, operating on the exact same logic underlying modern clinical NLP (Natural Language Processing) tools matching physician notes to corresponding medical literature.

## 9. Security & Privacy

> **"image here please and one cup of tea"**
> *A security perimeter diagram denoting where edge requests meet the API, highlighting the lack of authentication layers and showing image assets being briefly held in temporary localized storage partitions.*

**Patient Privacy Context:** The system does not process Protected Health Information (PHI) and operates entirely outside HIPAA/GDPR health mandates constraint boundaries.

**System Security Protocols:**
Currently, the codebase exposes no proprietary authentication or authorization logic (e.g., JWT, OAuth). It operates as a local utility proxy or relies on upstream API gateways handling authentication externally. 
*   **Data Handling:** Image assets are held in temporary volume directories. Scripts exist to systematically scrub and delete these assets to prevent memory overflow, ensuring that queried photographs (which may theoretically contain identifiable household layouts or personal domestic backgrounds) are not permanently warehoused by default.
*   **LLM Sanitization:** Input prompts are filtered through a validation cycle which actively suppresses prompt-injection attempts and forces "negative prompts" (which coincidentally is where the mandate to avoid "clinical" aesthetics is strictly enforced).

## 10. UI/UX Overview

This codebase is strictly a headless backend application wrapper and contains no direct user interface presentation layer (HTML pages, frontend frameworks, or mobile application views). 

**Envisioned UX Flow Based on API Topology:**
The API dictates that a frontend client will present the user with an upload interface, from which they will select style constraints via drop-down menus. Upon submitting, the user will experience a "loading" state (powered by the endpoint `GET /tasks/{task_id}`) as the backend GPU processes the image. Ultimately, the interface will present the altered image to the user. Tapping on distinct pieces of furniture in the completed image (powered by coordinate bounding endpoints) will transition the user to a secondary screen that displays localized pricing and an outbound link to retail web storefronts.

## 11. Limitations & Known Issues

1.  **VRAM Fragmentation/OOM Crashes:** The system attempts to run massive Stable Diffusion XL generation concurrently with YOLO Object Detection modules. The custom `ModelManager` actively prevents multiple concurrent image syntheses, which introduces processing bottlenecks (queue pileups) under heavy traffic.
2.  **Web Scraping Fragility:** The ecommerce sourcing mechanisms rely on parsing complex HTML properties from internet retailers. If large stores alter their DOM architecture, the scraper functions will break, returning Null financial data temporarily.
3.  **Generative Hallucinations:** Generative AI handles geometric rigidity imperfectly. While the system attempts to lock underlying room structures during "redesign," it may erroneously alter window placements, warp doorframes, or hallucinate impossible lighting scenarios.
4.  **No Persistence Layer:** Using local SQLite limits horizontal scaling. If the Docker container restarts, queued task memory is completely dissolved.

## 12. Future Recommendations

1.  **Scaling Infrastructure:** Replace the localized SQLite task tracking system with a production-grade external queuing service (like Redis + Celery) to allow for distributing image generation across multiple distinct physical GPU worker nodes.
2.  **API Hardening:** Implement a comprehensive Bearer Token authentication layer integrated symmetrically into the Pydantic schemas to strictly lock access to the heavyweight GPU endpoints.
3.  **Improved Product Validation:** Transition away from pure HTML web scraping toward integrating certified Affiliate APIs (e.g., Amazon Associates API, Wayfair API) to guarantee 100% price accuracy and reliable inventory stock verification for end-users.
4.  **Medical Utilization Shift:** Should the medical board exhibit an interest in applying this infrastructure clinically, the `GenerationService` and `DetectionService` core engines are entirely agnostic. By merely replacing the interior design LoRA weight files (`bohemian.safetensors`) with specialized radiology/pathology weight datasets, the identical micro-architecture could instantly pivot to bounding, segmenting, and visually analyzing diagnostic health imagery at scale.