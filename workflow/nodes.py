import json
import re
import uuid
from pathlib import Path

from langgraph.types import interrupt

from tools.image_generation import generate_image
from tools.instagram_publishing import publish_approved_instagram_image
from tools.s3_media_upload import upload_media_to_s3
from tools.s3_storage import save_to_s3, restore_from_s3
from workflow.state import MarketingWorkflowState


# The agents, filled in by build_marketing_graph()
agents = {}

# The 12 marketing agents, in the order the workflow runs them
AGENT_ORDER = [
    'customer_persona_node',
    'market_research_node',
    'competitor_analysis_node',
    'marketing_strategist_node',
    'lead_node',
    'content_planner_node',
    'content_writer_node',
    'creative_media_node',
    'quality_assurance_node',
    'publishing_node',
    'analytics_node',
    'optimization_node',
]

# If an agent is selected, these agents must run too
REQUIRED_AGENTS = {
    'publishing_node': ['content_writer_node', 'creative_media_node'],
    'content_writer_node': ['quality_assurance_node'],
    'optimization_node': ['analytics_node'],
}


def add_required_agents(selected: list):
    """Add the mandatory agents and return them in workflow order."""

    chosen = set(selected)

    # Publishing is checked first because it adds the content writer
    for agent, required in REQUIRED_AGENTS.items():
        if agent in chosen:
            chosen.update(required)

    return [agent for agent in AGENT_ORDER if agent in chosen]


def supervisor(state: MarketingWorkflowState):

    result = agents['supervisor'].invoke({'messages': [('user', state['user_request'])]})
    answer = result['messages'][-1].text

    # The agent replies in JSON. If it cannot be read, stop and run nothing.
    try:
        plan = json.loads(answer[answer.find('{'):answer.rfind('}') + 1])
    except ValueError:
        raise ValueError("The supervisor gave an unreadable reply. Please retry.")

    allowed = plan.get('allowed') is True
    reason = plan.get('reason', '')

    if not allowed:
        selected = []
    elif state.get('run_all'):
        selected = AGENT_ORDER.copy()
        reason = "Full campaign: all agents selected."
    else:
        selected = add_required_agents(plan.get('selected_agents', []))

    print(f"Supervisor: allowed={allowed}, selected={selected}")

    # Also clear values left over from an earlier run on the same thread
    return {
        'guardrail_allowed': allowed,
        'guardrail_reason': '' if allowed else reason,
        'selected_agents': selected,
        'supervisor_reason': reason if allowed else "Blocked by the input guardrail.",
        'final_response': '' if allowed else (
            reason or "I can only help with marketing requests."),
        'approval_decision': '',
        'qa_feedback': '',
        'qa_retry_count': 0,
    }


def guardrail_blocked(state: MarketingWorkflowState):
    return {'workflow_status': 'BLOCKED'}


def finalize(state: MarketingWorkflowState):

    update = {'workflow_status': 'COMPLETED'}

    if not state.get('selected_agents'):
        update['final_response'] = (
            "I can only help with marketing requests, such as competitors, "
            "market research, content or campaigns."
        )

    return update


def customer_persona(state: MarketingWorkflowState):

    prompt = f"""
Develop detailed customer personas for this product.
Identify customer segments, needs, pain points,
buying motivations and decision-making behaviour.

User request: {state['user_request']}
Product document: {state.get('document_name', '')}
"""

    result = agents['customer_persona'].invoke({'messages': [('user', prompt)]})

    return {'persona_output': result['messages'][-1].text}


def market_research(state: MarketingWorkflowState):

    prompt = f"""
Conduct market research for this product and campaign.
Identify industry trends, market opportunities,
customer behaviour and relevant market insights.

User request: {state['user_request']}
Product document: {state.get('document_name', '')}
Customer persona: {state.get('persona_output', 'Not provided')}
"""

    result = agents['market_research'].invoke({'messages': [('user', prompt)]})

    return {'market_research_output': result['messages'][-1].text}


def competitor_analysis(state: MarketingWorkflowState):

    prompt = f"""
Analyze relevant competitors.
Identify positioning, strengths, weaknesses,
marketing strategies and opportunities for differentiation.

User request: {state['user_request']}
Product document: {state.get('document_name', '')}
Market research: {state.get('market_research_output', 'Not provided')}
"""

    result = agents['competitor_analysis'].invoke({'messages': [('user', prompt)]})

    return {'competitor_analysis_output': result['messages'][-1].text}


def marketing_strategist(state: MarketingWorkflowState):

    prompt = f"""
Develop a marketing strategy with clear campaign objectives,
positioning, messaging and channel recommendations.

User request: {state['user_request']}
Customer persona: {state.get('persona_output', 'Not provided')}
Market research: {state.get('market_research_output', 'Not provided')}
Competitor analysis: {state.get('competitor_analysis_output', 'Not provided')}
"""

    result = agents['marketing_strategist'].invoke({'messages': [('user', prompt)]})

    return {'marketing_strategy_output': result['messages'][-1].text}


def lead(state: MarketingWorkflowState):

    result = agents['lead'].invoke({'messages': [('user', state['user_request'])]})

    return {'lead_output': result['messages'][-1].text}


def content_planner(state: MarketingWorkflowState):

    prompt = f"""
Create a structured content plan for Instagram. Include content
ideas, formats, themes and a recommended publishing schedule.

User request: {state['user_request']}
Marketing strategy: {state.get('marketing_strategy_output', 'Not provided')}
"""

    result = agents['content_planner'].invoke({'messages': [('user', prompt)]})

    return {'content_plan_output': result['messages'][-1].text}


def content_writer(state: MarketingWorkflowState):

    prompt = f"""
Write the Instagram content using the content plan, with a caption,
call to action and relevant hashtags.
If there is QA feedback, fix the issues it mentions.

Do not invent ingredients, certifications, clinical benefits,
features or performance claims. If information is missing, say so.

User request: {state['user_request']}
Product document: {state.get('document_name', '')}
Content plan: {state.get('content_plan_output', 'Not provided')}
QA feedback: {state.get('qa_feedback', '')}
"""

    result = agents['content_writer'].invoke({'messages': [('user', prompt)]})

    return {'content_output': result['messages'][-1].text}


def creative_media(state: MarketingWorkflowState):

    prompt = f"""
Create one image for this campaign. Call the generate_image tool.

User request: {state['user_request']}
Content: {state.get('content_output', 'Not provided')}
"""

    result = agents['creative_media'].invoke({'messages': [('user', prompt)]})

    # The image tool replies "Image generated successfully: <path>"
    replies = [m.text for m in result['messages'] if m.type == 'tool']
    paths = re.findall(r"Image generated successfully:\s*(.+\.png)", "\n".join(replies))

    # If the agent did not create an image, call the tool directly
    if not paths or not Path(paths[-1]).is_file():
        reply = generate_image.invoke({
            'prompt': (
                "Premium Instagram promotional poster, no text, no logos, "
                f"no medical claims. Campaign: {state['user_request']}"
            ),
            'filename': f"campaign_{uuid.uuid4().hex[:8]}.png",
        })
        print(reply)
        paths = re.findall(r"Image generated successfully:\s*(.+\.png)", reply)

    # Keep a permanent copy of the image in S3
    if paths:
        try:
            save_to_s3(paths[-1], 'images')
        except Exception as error:
            print(f"Image was not saved to S3: {error}")

    return {
        'creative_media_output': result['messages'][-1].text,
        'media_path': paths[-1] if paths else '',
    }


def quality_assurance(state: MarketingWorkflowState):

    prompt = f"""
Review this content for accuracy, quality and consistency with the request.
Reject or ask to revise unsupported ingredients, benefits, medical claims,
certifications or incorrect product information.

End with exactly one of these lines:
Overall Status: APPROVED
Overall Status: NEEDS REVISION
Overall Status: REJECTED

User request: {state['user_request']}
Product document: {state.get('document_name', '')}
Content: {state.get('content_output', 'See the user request')}
Image file: {state.get('media_path', '')}
"""

    result = agents['quality_assurance'].invoke({'messages': [('user', prompt)]})
    report = result['messages'][-1].text

    match = re.search(
        r"Overall\s+Status\W{0,30}?(APPROVED|NEEDS[\s_-]+REVISION|REJECTED)",
        report,
        re.IGNORECASE,
    )
    status = re.sub(r"[\s-]+", "_", match.group(1).upper()) if match else 'UNKNOWN'
    iteration = state.get('qa_retry_count', 0) + 1

    # After the maximum retries, accept the latest content
    if status == 'NEEDS_REVISION' and iteration > state.get('max_retries', 2):
        status = 'APPROVED'

    print(f"QA attempt {iteration}: {status}")

    update = {'qa_status': status, 'qa_feedback': report, 'qa_retry_count': iteration}

    if status in ('REJECTED', 'UNKNOWN'):
        update['workflow_status'] = 'QA_REJECTED'

    return update


def publishing(state: MarketingWorkflowState):

    prompt = f"""
Prepare this approved content for publishing.
Return a section starting "Caption:" followed by a section
starting "Media Upload Status:".
Do not publish to Instagram.

Content: {state.get('content_output', 'Not provided')}
Image file: {state.get('media_path', '')}
"""

    result = agents['publishing'].invoke({'messages': [('user', prompt)]})
    answer = result['messages'][-1].text

    match = re.search(
        r"Caption\**\s*:\**\s*(.*?)(?=\n\W*(?:\d+\W+)?Media Upload Status|\Z)",
        answer,
        re.IGNORECASE | re.DOTALL,
    )

    return {
        'publishing_output': answer,
        'caption': match.group(1).strip() if match else '',
    }


def human_approval(state: MarketingWorkflowState):

    request = {
        'type': 'HUMAN_PUBLISHING_APPROVAL',
        'message': "Please review the content before publishing.",
        'content': state.get('content_output', ''),
        'media_path': state.get('media_path', ''),
        'options': ['APPROVE', 'RECHECK', 'CANCEL'],
    }

    # Content that did not pass QA cannot be approved
    if state.get('qa_status') != 'APPROVED':
        request['message'] = "Publishing is blocked: QA has not approved this content."
        request['options'] = ['CANCEL', 'RECHECK']

    # The graph pauses here until a person gives an allowed answer
    while True:
        answer = interrupt(request)

        if isinstance(answer, dict):
            answer = answer.get('decision', '')

        decision = str(answer).strip().upper()

        if decision != 'APPROVE' or 'APPROVE' in request['options']:
            break

    # Anything other than APPROVE or RECHECK cancels
    if decision not in ('APPROVE', 'RECHECK'):
        decision = 'CANCEL'

    status = {
        'APPROVE': 'APPROVED',
        'RECHECK': 'REVISION_REQUIRED',
        'CANCEL': 'CANCELLED',
    }

    return {'approval_decision': decision, 'workflow_status': status[decision]}


def instagram_publish(state: MarketingWorkflowState):

    failed = {'publishing_status': 'FAILED', 'workflow_status': 'ERROR'}

    restore_from_s3(state.get('media_path'), 'images')

    # Never post without both approvals, a caption and an image
    if not (
        state.get('approval_decision') == 'APPROVE'
        and state.get('qa_status') == 'APPROVED'
        and state.get('caption')
        and Path(state.get('media_path') or '').is_file()
    ):
        print("Publishing blocked: approval, caption or image is missing.")
        return failed

    # Upload a fresh copy, because S3 links expire
    media_url = upload_media_to_s3.invoke({'file_path': state['media_path']})

    if not media_url.startswith('https://'):
        print(media_url)
        return failed

    result = publish_approved_instagram_image(
        image_url=media_url,
        caption=state['caption'],
        approval_decision=state['approval_decision'],
        qa_status=state['qa_status'],
    )
    print(result)

    post_id = re.search(r"published successfully\.\s*Post ID:\s*(\w+)", result)

    if not post_id:
        return failed

    return {
        'publishing_status': 'PUBLISHED',
        'instagram_post_id': post_id.group(1),
        'media_url': media_url,
    }


def analytics(state: MarketingWorkflowState):

    prompt = f"""
Retrieve and analyze the actual Instagram account and post performance.
Do not invent metrics. Clearly mark data that is unavailable.

User request: {state['user_request']}
Published post ID: {state.get('instagram_post_id', '')}
"""

    result = agents['analytics'].invoke({'messages': [('user', prompt)]})

    return {'analytics_report': result['messages'][-1].text}


def optimization(state: MarketingWorkflowState):

    prompt = f"""
Recommend actionable improvements to increase
marketing effectiveness and engagement.

User request: {state['user_request']}
Marketing strategy: {state.get('marketing_strategy_output', 'Not provided')}
Content: {state.get('content_output', 'Not provided')}
Analytics report: {state.get('analytics_report', 'Not provided')}
"""

    result = agents['optimization'].invoke({'messages': [('user', prompt)]})

    return {
        'optimization_output': result['messages'][-1].text,
        'workflow_status': 'COMPLETED',
    }
