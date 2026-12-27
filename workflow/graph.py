from langgraph.graph import StateGraph, START, END

from workflow import nodes
from workflow.nodes import AGENT_ORDER
from workflow.state import MarketingWorkflowState


# ------------------------------------------------------------
# Routers: only selected agents run, always in AGENT_ORDER
# ------------------------------------------------------------

def next_agent(state: MarketingWorkflowState, current: str = None):
    """Return the next selected agent after `current`."""

    start = AGENT_ORDER.index(current) + 1 if current else 0

    for node in AGENT_ORDER[start:]:
        if node in state['selected_agents']:
            return node

    return 'finalize_node'


def route_from(current: str = None):
    return lambda state: next_agent(state, current)


def route_from_supervisor(state: MarketingWorkflowState):
    if not state.get('guardrail_allowed', True):
        return 'guardrail_blocked_node'

    return next_agent(state)


def route_content(state: MarketingWorkflowState):

    # A revision asked by QA goes straight back to QA.
    # The first draft, or a person's RECHECK, gets a new image.
    new_image = (
        state.get('qa_retry_count', 0) == 0
        or state.get('approval_decision') == 'RECHECK'
    )

    if new_image and 'creative_media_node' in state['selected_agents']:
        return 'creative_media_node'

    return 'quality_assurance_node'


def route_qa(state: MarketingWorkflowState):

    if state['qa_status'] == 'NEEDS_REVISION':
        # Rewrite only if the content writer is part of this run
        if 'content_writer_node' in state['selected_agents']:
            return 'content_writer_node'
    elif state['qa_status'] != 'APPROVED':
        return END

    return next_agent(state, 'quality_assurance_node')


def route_approval(state: MarketingWorkflowState):
    return state['approval_decision']


def route_publish(state: MarketingWorkflowState):
    if state['publishing_status'] == 'PUBLISHED':
        return next_agent(state, 'publishing_node')

    return END


# ------------------------------------------------------------
# Graph
# ------------------------------------------------------------

def build_marketing_graph(agents: dict, checkpointer):

    nodes.agents.update(agents)

    graph = StateGraph(MarketingWorkflowState)

    # add nodes
    graph.add_node('supervisor_node', nodes.supervisor)
    graph.add_node('guardrail_blocked_node', nodes.guardrail_blocked)
    graph.add_node('customer_persona_node', nodes.customer_persona)
    graph.add_node('market_research_node', nodes.market_research)
    graph.add_node('competitor_analysis_node', nodes.competitor_analysis)
    graph.add_node('marketing_strategist_node', nodes.marketing_strategist)
    graph.add_node('lead_node', nodes.lead)
    graph.add_node('content_planner_node', nodes.content_planner)
    graph.add_node('content_writer_node', nodes.content_writer)
    graph.add_node('creative_media_node', nodes.creative_media)
    graph.add_node('quality_assurance_node', nodes.quality_assurance)
    graph.add_node('publishing_node', nodes.publishing)
    graph.add_node('human_approval_node', nodes.human_approval)
    graph.add_node('instagram_publish_node', nodes.instagram_publish)
    graph.add_node('analytics_node', nodes.analytics)
    graph.add_node('optimization_node', nodes.optimization)
    graph.add_node('finalize_node', nodes.finalize)

    # add edges
    targets = AGENT_ORDER + ['finalize_node']

    graph.add_edge(START, 'supervisor_node')
    graph.add_conditional_edges('supervisor_node', route_from_supervisor,
                                targets + ['guardrail_blocked_node'])
    graph.add_edge('guardrail_blocked_node', END)

    # these agents simply move on to the next selected agent
    for node in [
        'customer_persona_node',
        'market_research_node',
        'competitor_analysis_node',
        'marketing_strategist_node',
        'lead_node',
        'content_planner_node',
        'creative_media_node',
        'analytics_node',
        'optimization_node',
    ]:
        graph.add_conditional_edges(node, route_from(node), targets)

    graph.add_conditional_edges('content_writer_node', route_content,
                                ['creative_media_node', 'quality_assurance_node'])
    graph.add_conditional_edges('quality_assurance_node', route_qa, targets + [END])

    # publishing always needs a person's approval
    graph.add_edge('publishing_node', 'human_approval_node')
    graph.add_conditional_edges('human_approval_node', route_approval, {
        'APPROVE': 'instagram_publish_node',
        'RECHECK': 'content_writer_node',
        'CANCEL': END,
    })
    graph.add_conditional_edges('instagram_publish_node', route_publish, targets + [END])

    graph.add_edge('finalize_node', END)

    return graph.compile(checkpointer=checkpointer)
