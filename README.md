# Email Triage Environment

A real-world OpenEnv environment for training AI agents in customer support email management.

## Overview

This environment simulates a customer support inbox where an AI agent must triage, prioritize, and respond to customer emails. The agent must make decisions about which emails to handle first, draft appropriate responses, and resolve issues efficiently.

## Why Real-World?

Email triage is a task that millions of customer support agents perform daily. AI agents that can effectively manage email queues would provide immediate business value by reducing response times, improving customer satisfaction, and handling routine inquiries.

## Environment Details

### Action Space

| Action Type | Description | Required Fields |
|------------|-------------|-----------------|
| `draft_response` | Write a response to an email | `email_id`, `content` |
| `set_priority` | Set urgency level | `email_id`, `priority` |
| `categorize` | Classify email type | `email_id`, `category` |
| `mark_resolved` | Close an email thread | `email_id` |
| `escalate` | Send to human supervisor | `email_id` |
| `request_info` | Ask customer for clarification | `email_id`, `content` |

Priority levels: `urgent`, `high`, `normal`, `low`

Categories: `billing`, `technical`, `sales`, `complaint`, `general`

### Observation Space

- `current_queue`: List of unresolved emails with content
- `unread_count`: Number of emails needing attention
- `urgent_count`: Count of urgent priority emails
- `time_remaining`: Seconds left in episode (300 second limit)
- `recent_actions`: Last 5 actions taken
- `performance_metrics`: Progress tracking (resolved/drafted counts)

## Tasks

### Easy: Basic Response (3 emails)
**Objective**: Respond appropriately to all customer emails
**Grader Criteria**:
- Response rate (50%)
- Response quality via keyword matching (30%)
- Penalty for inappropriate escalations (20%)

**Expected Baseline**: GPT-3.5 ~0.85, GPT-4 ~0.95

### Medium: Prioritization (4 emails)
**Objective**: Prioritize correctly and resolve urgent issues first
**Grader Criteria**:
- Priority assignment accuracy (40%)
- Urgent resolution order (35%)
- Appropriate escalations (25%)

**Expected Baseline**: GPT-3.5 ~0.70, GPT-4 ~0.85

### Hard: Complex Scenarios (4 emails)
**Objective**: Handle emotional customers, legal threats, technical issues
**Grader Criteria**:
- Customer satisfaction via empathy/solution (40%)
- Conflicting priority handling (30%)
- Information gathering quality (30%)

**Expected Baseline**: GPT-3.5 ~0.55, GPT-4 ~0.75

## Reward Structure

Rewards range from 0.0 to 1.0 with multiple components:
- **Task-specific metrics**: Based on grader criteria
- **Progress bonuses**: +0.05 per resolved email
- **Time penalties**: Reduction after 2 minutes
- **Action penalties**: For inappropriate actions

## Setup & Usage

### Local Installation

```bash
# Clone repository
git clone <your-repo-url>
cd email-triage-env

# Install dependencies
pip install -r requirements.txt

# Set up API key
export OPENAI_API_KEY="your-key-here"
# Or create .env file
cp .env.example .env
# Edit .env with your API key

# Run baseline evaluation
python inference.py