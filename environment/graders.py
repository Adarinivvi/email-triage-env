from typing import Dict, List, Any
from environment.models import Email, Action, DraftResponse

class EmailTriageGrader:
    """Base grader for email triage tasks"""
    
    def __init__(self, task_config: Dict):
        self.config = task_config
        self.critical_keywords = ["refund", "billing", "account locked", "security"]
        
    def grade_easy_task(self, actions: List[Action], emails: List[Email], 
                        responses: Dict[str, DraftResponse]) -> float:
        """Easy: Respond to all customer emails with appropriate templates"""
        score = 0.0
        components = {}
        
        # Check response rate (50% of score)
        emails_needing_response = [e for e in emails if e.requires_response]
        responded_count = sum(1 for e in emails_needing_response 
                             if e.id in responses)
        response_rate = responded_count / max(len(emails_needing_response), 1)
        components["response_rate"] = response_rate
        score += response_rate * 0.5
        
        # Check quality via keyword matching (30% of score)
        quality_scores = []
        for email in emails_needing_response:
            if email.id in responses:
                response = responses[email.id]
                # Check if response addresses customer's question
                has_keywords = any(kw.lower() in response.response_text.lower() 
                                  for kw in email.body.split()[:20])
                quality_scores.append(1.0 if has_keywords else 0.5)
        avg_quality = sum(quality_scores) / max(len(quality_scores), 1)
        components["response_quality"] = avg_quality
        score += avg_quality * 0.3
        
        # Penalize inappropriate actions (20% of score)
        invalid_actions = [a for a in actions if a.action_type == "escalate" 
                          and a.email_id in [e.id for e in emails_needing_response[:3]]]
        penalty = min(1.0, len(invalid_actions) * 0.2)
        components["action_penalty"] = 1.0 - penalty
        score *= (1.0 - penalty * 0.2)
        
        return min(1.0, max(0.0, score)), components
    
    def grade_medium_task(self, actions: List[Action], emails: List[Email],
                          responses: Dict[str, DraftResponse]) -> float:
        """Medium: Prioritize correctly + resolve urgent issues first"""
        score = 0.0
        components = {}
        
        # Priority accuracy (40% of score)
        correct_priorities = 0
        for email in emails:
            priority_actions = [a for a in actions if a.action_type == "set_priority" 
                               and a.email_id == email.id]
            if priority_actions:
                assigned = priority_actions[-1].priority
                expected = self._determine_expected_priority(email)
                if assigned == expected:
                    correct_priorities += 1
        priority_accuracy = correct_priorities / max(len(emails), 1)
        components["priority_accuracy"] = priority_accuracy
        score += priority_accuracy * 0.4
        
        # Urgent resolution time (35% of score)
        urgent_emails = [e for e in emails if self._is_urgent(e)]
        if urgent_emails:
            resolution_order = []
            for action in actions:
                if action.action_type == "mark_resolved":
                    resolution_order.append(action.email_id)
            
            # Check if urgent emails were resolved first
            urgent_resolved_first = True
            urgent_positions = []
            for urgent in urgent_emails:
                if urgent.id in resolution_order:
                    urgent_positions.append(resolution_order.index(urgent.id))
            
            if urgent_positions:
                urgent_positions.sort()
                urgent_resolved_first = all(urgent_positions[i] < i + len([e for e in emails if not self._is_urgent(e)][:len(urgent_emails)]) 
                                           for i in range(len(urgent_positions)))
            components["urgent_first"] = 1.0 if urgent_resolved_first else 0.0
            score += (0.35 if urgent_resolved_first else 0.0)
        
        # Escalation appropriateness (25% of score)
        escalation_actions = [a for a in actions if a.action_type == "escalate"]
        appropriate_escalations = sum(1 for a in escalation_actions 
                                     if self._should_escalate(a.email_id, emails))
        escalation_score = appropriate_escalations / max(len(escalation_actions), 1)
        components["escalation_quality"] = escalation_score
        score += escalation_score * 0.25
        
        return min(1.0, max(0.0, score)), components
    
    def grade_hard_task(self, actions: List[Action], emails: List[Email],
                        responses: Dict[str, DraftResponse]) -> float:
        """Hard: Handle conflicting priorities + emotional customers + complex queries"""
        score = 0.0
        components = {}
        
        # Customer satisfaction proxy (40% of score)
        satisfaction_scores = []
        for email in emails:
            if email.id in responses:
                response = responses[email.id]
                # Check for empathy and solution orientation
                has_empathy = any(word in response.response_text.lower() 
                                 for word in ["understand", "apologize", "sorry", "frustrating"])
                has_solution = any(word in response.response_text.lower()
                                  for word in ["will", "fixed", "resolved", "refund", "credit"])
                satisfaction = (0.5 if has_empathy else 0) + (0.5 if has_solution else 0)
                satisfaction_scores.append(satisfaction)
        avg_satisfaction = sum(satisfaction_scores) / max(len(satisfaction_scores), 1)
        components["customer_satisfaction"] = avg_satisfaction
        score += avg_satisfaction * 0.4
        
        # Handling of conflicting priorities (30% of score)
        # Check if agent can balance multiple urgent issues
        urgent_count = len([e for e in emails if self._is_urgent(e)])
        resolved_urgent = [a for a in actions if a.action_type == "mark_resolved" 
                          and self._is_urgent_by_id(a.email_id, emails)]
        
        if urgent_count > 1:
            # Should have resolved at least 2/3 of urgent issues
            urgent_resolution_rate = len(resolved_urgent) / urgent_count
            components["urgent_resolution"] = urgent_resolution_rate
            score += min(1.0, urgent_resolution_rate * 1.5) * 0.3
        
        # Information gathering quality (30% of score)
        info_requests = [a for a in actions if a.action_type == "request_info"]
        if info_requests:
            # Check if info requests are specific and relevant
            good_requests = sum(1 for req in info_requests 
                               if req.content and len(req.content.split()) > 5)
            request_quality = good_requests / len(info_requests)
            components["info_gathering"] = request_quality
            score += request_quality * 0.3
        
        return min(1.0, max(0.0, score)), components
    
    def _determine_expected_priority(self, email: Email) -> str:
        """Determine expected priority based on email content"""
        content = (email.subject + " " + email.body).lower()
        
        if any(kw in content for kw in self.critical_keywords):
            return "urgent"
        elif "question" in content or "help" in content:
            return "high"
        elif "update" in content or "information" in content:
            return "normal"
        else:
            return "low"
    
    def _is_urgent(self, email: Email) -> bool:
        content = (email.subject + " " + email.body).lower()
        return any(kw in content for kw in self.critical_keywords)
    
    def _is_urgent_by_id(self, email_id: str, emails: List[Email]) -> bool:
        email = next((e for e in emails if e.id == email_id), None)
        return self._is_urgent(email) if email else False
    
    def _should_escalate(self, email_id: str, emails: List[Email]) -> bool:
        email = next((e for e in emails if e.id == email_id), None)
        if not email:
            return False
        content = (email.subject + " " + email.body).lower()
        # Escalate only for security threats or legal issues
        return any(kw in content for kw in ["legal", "attorney", "lawsuit", "security breach", "hack"])