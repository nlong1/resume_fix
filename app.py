from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
import torch

app = FastAPI()

# Global variables for models
models = {}
tokenizers = {}

class ResumeRequest(BaseModel):
    resume_text: str
    model_type: str = "bart"  # "bart" or "gpt2"

class ResumeResponse(BaseModel):
    original: str
    refined: str
    model_used: str

# Load models on startup
@app.on_event("startup")
async def load_models():
    """Load both models when the app starts"""
    print("Loading models...")

    # Load BART model
    try:
        models["bart"] = AutoModelForSeq2SeqLM.from_pretrained("nateCanCode/bart-resume")
        tokenizers["bart"] = AutoTokenizer.from_pretrained("nateCanCode/bart-resume")
        print("✓ BART model loaded")
    except Exception as e:
        print(f"✗ Failed to load BART: {e}")

    # Load GPT-2 model
    try:
        tokenizers["gpt2"] = AutoTokenizer.from_pretrained("nateCanCode/gpt2-resume-fixer")
        if tokenizers["gpt2"].pad_token is None:
            tokenizers["gpt2"].pad_token = tokenizers["gpt2"].eos_token
        models["gpt2"] = AutoModelForCausalLM.from_pretrained("nateCanCode/gpt2-resume-fixer")
        print("✓ GPT-2 model loaded")
    except Exception as e:
        print(f"✗ Failed to load GPT-2: {e}")
        import traceback
        traceback.print_exc()

    print("Models loaded successfully!")

def refine_with_bart(resume_text: str, model, tokenizer, max_length: int = 512) -> str:
    """Refine resume using BART seq2seq model"""
    inputs = tokenizer(
        resume_text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True
    )

    outputs = model.generate(
        **inputs.to(model.device),
        max_length=max_length,
        num_beams=4,
        early_stopping=True
    )

    refined = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return refined

def refine_with_gpt2(resume_text: str, model, tokenizer, max_length: int = 512) -> str:
    """Refine resume using GPT-2 causal LM model"""
    # Format with the training pattern
    prompt = f"{{INFORMAL: {resume_text}}} {{FORMAL:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length
    )

    input_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs.to(model.device),
        max_new_tokens=max_length,
        num_beams=4,
        early_stopping=True,
        pad_token_id=tokenizer.eos_token_id
    )

    # Decode only the new tokens (the FORMAL part)
    refined = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

    # Clean up if it has closing brace
    if "}" in refined:
        refined = refined.split("}")[0].strip()

    return refined.strip()

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "available_models": list(models.keys()),
        "message": "Resume refinement API is ready!"
    }

@app.post("/refine", response_model=ResumeResponse)
async def refine_resume(request: ResumeRequest):
    """
    Refine a resume using the specified model.

    Args:
        resume_text: The original resume text to refine
        model_type: Either "bart" or "gpt2" (default: "bart")

    Returns:
        ResumeResponse with original text, refined text, and model used
    """
    model_type = request.model_type.lower()

    # Validate model type
    if model_type not in ["bart", "gpt2"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model_type '{model_type}'. Must be 'bart' or 'gpt2'"
        )

    # Check if model is loaded
    if model_type not in models:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_type}' is not available. Check server logs."
        )

    # Get model and tokenizer
    model = models[model_type]
    tokenizer = tokenizers[model_type]

    try:
        # Refine based on model type
        if model_type == "bart":
            refined_text = refine_with_bart(request.resume_text, model, tokenizer)
        else:  # gpt2
            refined_text = refine_with_gpt2(request.resume_text, model, tokenizer)

        return ResumeResponse(
            original=request.resume_text,
            refined=refined_text,
            model_used=model_type
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error refining resume: {str(e)}"
        )

@app.get("/models")
async def list_models():
    """List available models and their status"""
    return {
        "models": {
            name: "loaded" if name in models else "not loaded"
            for name in ["bart", "gpt2"]
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)