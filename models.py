"""
CrisisOS - Models
Dict-based data structures (no dataclasses) for maximum compatibility.
"""

# ─── Crisis Categories ────────────────────────────────────────────────────────
CRISIS_CATEGORIES = ["airline", "doctor", "manager", "spouse", "restaurant"]

# ─── Channel Options ──────────────────────────────────────────────────────────
CHANNELS = ["phone", "email", "chat", "in_person"]

# ─── Crisis Templates ─────────────────────────────────────────────────────────
CRISIS_TEMPLATES = [
    {
        "category": "airline",
        "description": "Flight cancelled - need urgent rebooking on alternative route.",
        "actor": "Airline Support",
        "base_deadline": 5,
        "policies": {"rebooking_fee": 0, "same_day_available": True},
        "color": "#3BA4FF",
        "icon": "[A]",
    },
    {
        "category": "doctor",
        "description": "Prescription running out - need emergency refill approval.",
        "actor": "Doctor's Office",
        "base_deadline": 4,
        "policies": {"telehealth_allowed": True, "emergency_slots": 2},
        "color": "#00D4FF",
        "icon": "[D]",
    },
    {
        "category": "manager",
        "description": "Critical project deadline moved up by 2 days - team needs direction.",
        "actor": "Manager",
        "base_deadline": 6,
        "policies": {"overtime_approved": False, "scope_reducible": True},
        "color": "#FF6B6B",
        "icon": "[M]",
    },
    {
        "category": "spouse",
        "description": "Anniversary dinner reservation needs rescheduling - emotionally sensitive.",
        "actor": "Spouse",
        "base_deadline": 3,
        "policies": {"budget_flexible": True, "date_movable": True},
        "color": "#FF9F43",
        "icon": "[S]",
    },
    {
        "category": "restaurant",
        "description": "Group reservation for 12 — 3 guests have severe dietary restrictions.",
        "actor": "Restaurant Manager",
        "base_deadline": 4,
        "policies": {"vegan_options": True, "allergy_menu": True},
        "color": "#A29BFE",
        "icon": "[R]",
    },
]

# ─── Policy Drift Events ──────────────────────────────────────────────────────
POLICY_DRIFT_EVENTS = [
    {
        "target": "airline",
        "field": "rebooking_fee",
        "new_value": 75,
        "message": "[!] DRIFT: Airline added $75 rebooking fee mid-negotiation!",
    },
    {
        "target": "doctor",
        "field": "telehealth_allowed",
        "new_value": False,
        "message": "[!] DRIFT: Telehealth services suspended - in-person required!",
    },
    {
        "target": "manager",
        "field": "overtime_approved",
        "new_value": True,
        "message": "[!] DRIFT: Manager approved overtime - new option available!",
    },
    {
        "target": "restaurant",
        "field": "vegan_options",
        "new_value": False,
        "message": "[!] DRIFT: Restaurant lost vegan chef - menu changed!",
    },
    {
        "target": "spouse",
        "field": "budget_flexible",
        "new_value": False,
        "message": "[!] DRIFT: Budget constraints tightened - plan accordingly!",
    },
]

# ─── Actor Response Bank ──────────────────────────────────────────────────────
ACTOR_RESPONSES = {
    "airline": {
        "phone": [
            "Let me pull up your booking right now.",
            "I see three alternatives — want me to list them?",
            "We have a 6 AM departure tomorrow with seats available.",
            "Your rebooking is confirmed. Check email for confirmation.",
        ],
        "email": [
            "Thank you for contacting us. Processing your request within 2 hours.",
            "Rebooking options sent to your registered email.",
            "Your case has been escalated to priority handling.",
        ],
        "chat": [
            "Found an alternative flight! Departing in 3 hours.",
            "Checking seat availability... one moment.",
            "Confirmed! Your new boarding pass is on its way.",
        ],
        "in_person": [
            "Welcome to the desk — I'll handle this immediately.",
            "We have priority lanes for rebooking at Counter 4.",
        ],
    },
    "doctor": {
        "phone": [
            "Doctor will call you back within 30 minutes.",
            "I can authorize a 7-day emergency supply right now.",
            "The prescription has been sent to your pharmacy.",
            "You're scheduled for a telehealth call in 20 minutes.",
        ],
        "email": [
            "Your refill request is being reviewed by the physician.",
            "Prescription authorization sent to pharmacy — allow 2 hours.",
        ],
        "chat": [
            "Doctor approved the emergency refill. Pharmacy notified.",
            "Sending prescription electronically now.",
            "Telehealth appointment confirmed for this afternoon.",
        ],
        "in_person": [
            "Doctor can see you in 45 minutes — please take a seat.",
            "We'll fast-track your prescription immediately.",
        ],
    },
    "manager": {
        "phone": [
            "Let's get the team on a call right now.",
            "I can extend the deadline by 24 hours if you can cut scope.",
            "Approved — use the reserve budget.",
            "Good thinking. I'll email the stakeholders.",
        ],
        "email": [
            "Adjusting the project timeline — will notify the team.",
            "Scope reduction approved. Document and send EOD.",
            "Noted. Let's discuss in tomorrow's standup.",
        ],
        "chat": [
            "On it. Calling emergency stand-up in 10 minutes.",
            "Approved. Update the Jira board and notify leads.",
            "Good call. I'll back you up with the client.",
        ],
        "in_person": [
            "Sit down — let's solve this right now.",
            "Here's what we do: cut features 3 and 5, ship by Friday.",
        ],
    },
    "spouse": {
        "phone": [
            "That works! I appreciate you making it a priority.",
            "Oh, that restaurant has been on my list — perfect!",
            "I understand. Let's do Saturday instead.",
            "❤️ Thank you for handling this.",
        ],
        "email": [
            "Got your message. Saturday evening works perfectly.",
            "I'll get dressed up — can't wait!",
        ],
        "chat": [
            "❤️ Aww, yes! Saturday is even better.",
            "Sounds romantic! Looking forward to it.",
            "You always come through. See you then! 💕",
        ],
        "in_person": [
            "I love when you handle things like this. Yes, absolutely!",
            "You're the best. Saturday it is.",
        ],
    },
    "restaurant": {
        "phone": [
            "We can absolutely accommodate all dietary needs.",
            "Our chef has full vegan and allergy-free menu ready.",
            "Reservation for 12 confirmed with special menu noted.",
            "Table will be set up by 7 PM — call if anything changes.",
        ],
        "email": [
            "Confirmation email sent. Dietary requirements logged.",
            "We've noted all restrictions — full menu attached.",
        ],
        "chat": [
            "Done! Special dietary menu prepared for your group.",
            "Confirmed for Saturday at 7 PM. Table by the window!",
            "All 12 seats reserved. Dietary notes passed to chef.",
        ],
        "in_person": [
            "Let me introduce you to our head chef who will manage your group.",
            "Walk-in welcome — we'll seat your group in the private room.",
        ],
    },
}


# ─── Helper Constructors ──────────────────────────────────────────────────────

def make_action(channel, message, urgency):
    """Construct a valid action dict."""
    return {
        "channel": str(channel),
        "message": str(message),
        "urgency": max(1, min(10, int(urgency))),
    }


def make_crisis_from_template(template, difficulty=1):
    """Instantiate a crisis from a template."""
    import random, copy
    return {
        "id": f"{template['category']}_{random.randint(1000, 9999)}",
        "category": template["category"],
        "description": template["description"],
        "actor": template["actor"],
        "deadline_steps": template["base_deadline"] + random.randint(0, difficulty),
        "policies": copy.deepcopy(template["policies"]),
        "status": "pending",         # pending | in_progress | resolved | failed
        "satisfaction": 0.0,
        "steps_taken": 0,
        "resolved_at_step": None,
        "color": template["color"],
        "icon": template["icon"],
    }
