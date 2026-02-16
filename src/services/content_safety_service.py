from azure.ai.contentsafety import ContentSafetyClient
from azure.ai.contentsafety.models import AnalyzeTextOptions, TextCategory
from azure.core.credentials import AzureKeyCredential
from ..config import get_settings
import logging

logger = logging.getLogger(__name__)


class ContentSafetyService:
    """Azure AI Content Safety for input validation"""
    
    def __init__(self):
        settings = get_settings()
        self.client = ContentSafetyClient(
            endpoint=settings.content_safety_endpoint,
            credential=AzureKeyCredential(settings.content_safety_key)
        )
    
    async def check_text_safety(self, text: str, threshold: int = 4) -> tuple[bool, str]:
        """
        Check if text is safe
        
        Args:
            text: Input text to check
            threshold: Severity threshold (0-6, default 4 = medium-high)
            
        Returns:
            (is_safe, reason)
        """
        try:
            request = AnalyzeTextOptions(text=text)
            response = self.client.analyze_text(request)
            
            for category in response.categories_analysis:
                if category.severity >= threshold:
                    return False, f"Content flagged: {category.category}"
            
            return True, ""
            
        except Exception as e:
            logger.error(f"Content safety check failed: {e}")
            # Fail open - don't block on service errors
            return True, ""


# Global instance
content_safety_service = ContentSafetyService()