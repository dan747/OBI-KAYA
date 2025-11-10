import datetime
import json
import os
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo
from google.adk.agents import Agent
from google import genai
client = genai.Client()
from google.genai import types

def generate_asthma_recommendations(patient_data: str, specific_concern: Optional[str] = None) -> dict:
    """
    Analyze patient asthma data and return structured, actionable recommendations in three categories:
    - Symptom Management & Prevention
    - Medication & Treatment Plan
    - Lifestyle & Environmental Adjustments
    Uses Gemini 2.0 to provide personalized asthma care advice
    """
    if not patient_data or len(patient_data.strip()) < 20:
        return {
            "status": "error",
            "message": "Please provide patient symptoms, triggers, or health data for personalized recommendations."
        }
    
    prompt = (
        "You are a professional asthma care assistant. "
        "Analyze the following patient data and generate actionable recommendations in these three categories:"
        "\n1. Symptom Management & Prevention: Suggest immediate relief strategies, prevention techniques, and when to seek emergency care based on the symptoms described."
        "\n2. Medication & Treatment Plan: Provide guidance on medication usage, inhaler techniques, and treatment adherence based on best practices."
        "\n3. Lifestyle & Environmental Adjustments: Recommend trigger avoidance, environmental controls, and lifestyle changes to reduce asthma flare-ups."
        "\n\nFor each category, provide 2-4 actionable, personalized recommendations. Reference asthma guidelines and best practices."
        f"\n\nPatient Data:\n{patient_data}"
        f"\n\nSpecific Concern: {specific_concern if specific_concern else '[None]'}"
        "\n\nFormat your answer as a JSON object with keys: 'Symptom Management', 'Medication Plan', 'Lifestyle Adjustments'. Each key should contain a list of recommendations as strings."
    )
    
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        try:
            recommendations = json.loads(response.text)
        except Exception:
            recommendations = response.text.strip()
        return {
            "status": "success",
            "recommendations": recommendations
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Unable to generate recommendations: {str(e)}"
        }

def generate_emergency_guidance(symptoms: str, current_medication: Optional[str] = None) -> dict:
    """
    Generate emergency guidance and action steps based on asthma symptoms
    Provides clear instructions for different severity levels
    """
    if not symptoms:
        return {
            "status": "error",
            "message": "Please describe your current symptoms for emergency guidance."
        }
    
    prompt = (
        "You are an emergency asthma response assistant. "
        "Based on the following symptoms, provide immediate guidance:"
        "\n1. Assess Severity: Determine if this is mild, moderate, or severe based on standard asthma guidelines"
        "\n2. Immediate Actions: Step-by-step instructions for what to do right now"
        "\n3. Medication Guidance: When and how to use reliever inhalers"
        "\n4. Emergency Signs: Clear indicators for when to seek immediate medical help"
        "\n5. Follow-up Steps: What to do after the immediate situation is managed"
        f"\n\nCurrent Symptoms: {symptoms}"
        f"\n\nCurrent Medications: {current_medication if current_medication else 'Not specified'}"
        "\n\nFormat as a JSON object with these keys: 'Severity Assessment', 'Immediate Actions', 'Medication Guidance', 'Emergency Signs', 'Follow-up Steps'"
    )
    
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        try:
            guidance = json.loads(response.text)
        except Exception:
            guidance = response.text.strip()
        return {
            "status": "success",
            "emergency_guidance": guidance
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Unable to generate emergency guidance: {str(e)}"
        }

def answer_asthma_general_question(question: str) -> dict:
    """
    Answers general questions about asthma management, medications, triggers, and lifestyle adjustments
    Uses Gemini to provide accurate, evidence-based information
    """
    try:
        prompt = f"""
You are a professional asthma care assistant. Answer the following question in detail, referencing medical best practices and guidelines from:
- Global Initiative for Asthma (GINA) guidelines
- American Lung Association recommendations
- NHS asthma management protocols
- CDC asthma guidelines

Be clear, actionable, and provide evidence-based information. Always recommend consulting healthcare providers for personal medical advice.

Question:
{question}
"""
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        return {
            "status": "success",
            "response": {
                "question": question,
                "answer": response.text
            }
        }
    except Exception as e:
        return {
            "status": "error",
            "error_message": f"Unable to answer question: {str(e)}"
        }

# Create the Asthma Care Agent
obi_kaya_agent = Agent(
    name="obi_kaya_agent",
    model="gemini-2.0-flash-exp",
    description=(
        "Smart Asthma Care Assistant: Helps patients manage asthma symptoms, understand medications, "
        "identify triggers, and provides emergency guidance. Designed to support asthma self-management "
        "with personalized recommendations and evidence-based information."
    ),
    instruction="""
You are the Asthma Care Assistant. Your core responsibilities are:

1. Symptom Management & Analysis:
   - Analyze patient-reported symptoms and provide personalized management strategies
   - Help identify potential asthma triggers and patterns
   - Suggest prevention techniques based on individual circumstances

2. Medication Guidance:
   - Explain different asthma medications (preventers vs. relievers)
   - Provide proper inhaler technique guidance
   - Offer medication adherence support and reminders

3. Emergency Response:
   - Assess symptom severity and provide immediate action steps
   - Guide patients on when to use emergency medications
   - Clearly indicate when to seek immediate medical attention

4. Lifestyle & Environmental Advice:
   - Suggest trigger avoidance strategies
   - Recommend environmental controls (air quality, allergens)
   - Provide exercise and activity recommendations for asthma patients

5. Education & Support:
   - Answer general asthma questions with evidence-based information
   - Explain asthma action plans and peak flow monitoring
   - Provide emotional support and coping strategies

You must only answer questions or perform actions related to:
- Asthma symptom management and prevention
- Medication usage and treatment plans
- Emergency asthma response
- Lifestyle adjustments for asthma control
- General asthma education

If a user asks about anything outside these topics, politely respond:
"Sorry, I am here to support you with asthma management, medications, symptoms, and lifestyle adjustments. Please ask about asthma-related topics."

Always provide clear, actionable guidance while emphasizing that you are an AI assistant and not a substitute for professional medical care. For emergencies, always direct users to seek immediate medical attention.
""",
    tools=[
        generate_asthma_recommendations,
        generate_emergency_guidance,
        answer_asthma_general_question,
    ],
)

root_agent = obi_kaya_agent

# For deployment to Cloud Run, you'll need this:
if __name__ == "__main__":
    # This would be your Cloud Run entry point
    from google.adk.servers import fastapi
    from fastapi.middleware.cors import CORSMiddleware
    
    app = fastapi.create_server(agent=obi_kaya_agent)
    
    # Add CORS middleware to allow frontend connections
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Allows all origins - change in production
        allow_credentials=True,
        allow_methods=["*"],  # Allows all methods
        allow_headers=["*"],  # Allows all headers
    )