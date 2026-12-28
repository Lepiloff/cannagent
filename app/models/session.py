from datetime import datetime
from typing import List, Optional, Dict, Set, Any
from pydantic import BaseModel, Field
import uuid
import json


class ConversationSession(BaseModel):
    """Enhanced session model с восстановлением контекста"""
    
    session_id: str = Field(..., description="Unique session identifier")
    created_at: datetime = Field(default_factory=datetime.now, description="Session creation time")
    last_activity: datetime = Field(default_factory=datetime.now, description="Last activity timestamp")
    detected_language: Optional[str] = Field(default=None, description="Detected user language (es/en)")
    awaiting_strain_name: bool = False
    pending_strain_names: List[str] = Field(default_factory=list)
    preferred_language: Optional[str] = None
    is_restored: bool = Field(default=False, description="Flag for restored session")
    
    # История с ограничением (максимум 20 групп рекомендаций)
    recommended_strains_history: List[List[int]] = Field(
        default_factory=list,
        description="History of recommended strain IDs (max 20)"
    )
    current_topic: Optional[str] = Field(default=None, description="Current conversation topic")
    previous_topics: List[str] = Field(default_factory=list, description="Previous topics in session")
    
    # Накопленные предпочтения пользователя
    user_preferences: Dict[str, Set[str]] = Field(
        default_factory=dict,
        description="Accumulated user preferences"
    )
    
    # Детальная история разговора (максимум 50 сообщений)
    conversation_history: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Detailed conversation history (max 50)"
    )

    # Search context for "otras opciones" / "more options" inheritance
    last_search_context: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Filters from last successful search (category, helps_with, effects, etc.) for context inheritance"
    )
    
    class Config:
        # Для корректной сериализации Set
        json_encoders = {
            set: list
        }
    
    def has_strains(self) -> bool:
        """Проверка наличия рекомендованных сортов"""
        return bool(self.recommended_strains_history)
    
    def get_last_strains(self) -> List[int]:
        """Безопасное получение последних сортов"""
        if self.recommended_strains_history:
            return self.recommended_strains_history[-1]
        return []
    
    def add_strain_recommendation(self, strain_ids: List[int]):
        """Добавить новую группу рекомендованных сортов"""
        if strain_ids:
            self.recommended_strains_history.append(strain_ids)
            # Ограничиваем историю максимум 20 группами
            if len(self.recommended_strains_history) > 20:
                self.recommended_strains_history = self.recommended_strains_history[-20:]
    
    def add_conversation_entry(self, query: str, response: str, intent: Optional[str] = None):
        """Добавить запись в историю разговора"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response": response,
            "intent": intent
        }
        self.conversation_history.append(entry)
        # Ограничиваем историю максимум 50 записями
        if len(self.conversation_history) > 50:
            self.conversation_history = self.conversation_history[-50:]
    
    def update_topic(self, new_topic: str):
        """Обновить текущую тему разговора"""
        if self.current_topic and self.current_topic != new_topic:
            self.previous_topics.append(self.current_topic)
            # Ограничиваем историю тем
            if len(self.previous_topics) > 10:
                self.previous_topics = self.previous_topics[-10:]
        self.current_topic = new_topic
    
    def update_preferences(self, category: str, values: List[str]):
        """Обновить пользовательские предпочтения"""
        if category not in self.user_preferences:
            self.user_preferences[category] = set()
        self.user_preferences[category].update(values)
    
    def update_activity(self):
        """Обновить время последней активности"""
        self.last_activity = datetime.now()
    
    def to_json(self) -> str:
        """Сериализация в JSON для Redis"""
        # Конвертируем Set в list для JSON
        data = self.model_dump()

        # Обработка user_preferences (Set -> List)
        if data.get('user_preferences'):
            data['user_preferences'] = {
                k: list(v) if isinstance(v, set) else v
                for k, v in data['user_preferences'].items()
            }

        return json.dumps(data, default=str)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'ConversationSession':
        """Десериализация из JSON"""
        data = json.loads(json_str)

        # Восстановление Set из list
        if data.get('user_preferences'):
            data['user_preferences'] = {
                k: set(v) if isinstance(v, list) else v
                for k, v in data['user_preferences'].items()
            }

        # Восстановление datetime из строки
        for field in ['created_at', 'last_activity']:
            if data.get(field) and isinstance(data[field], str):
                try:
                    data[field] = datetime.fromisoformat(data[field])
                except ValueError:
                    data[field] = datetime.now()

        return cls(**data)
    
    @classmethod
    def create_new(cls) -> 'ConversationSession':
        """Создать новую сессию"""
        return cls(
            session_id=str(uuid.uuid4()),
            created_at=datetime.now(),
            last_activity=datetime.now()
        )
