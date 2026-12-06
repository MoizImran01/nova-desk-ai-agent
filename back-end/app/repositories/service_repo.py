from typing import List, Optional

from sqlmodel import Session

from app.core.cache import service_catalog_cache
from app.models.domain import Service
from app.repositories.base import BaseRepository

_CATALOG_CACHE_KEY = "all_services"


class ServiceRepository(BaseRepository[Service]):
    """
    Data access layer for spa `Service` catalog queries and exact service lookup.
    Uses Tier-1 TTL caching (`service_catalog_cache`) so repeated booking and
    modification turns do not hit PostgreSQL on every turn.
    """

    def __init__(self, session: Session) -> None:
        super().__init__(session, Service)

    def list_all(self) -> List[Service]:
        cached_services = service_catalog_cache.get(_CATALOG_CACHE_KEY)
        if cached_services is not None:
            return cached_services

        db_services = super().list_all()
        # Snapshot into detached SQLModel instances so they can be safely read across sessions
        detached_snapshots = [
            Service(
                id=svc.id,
                name=svc.name,
                description=svc.description,
                price=svc.price,
                duration_minutes=svc.duration_minutes,
                category_id=svc.category_id,
            )
            for svc in db_services
        ]
        if detached_snapshots:
            service_catalog_cache.set(_CATALOG_CACHE_KEY, detached_snapshots)
        return detached_snapshots

    def list_names(self) -> tuple[str, ...]:
        """Return the canonical catalog service names (backed by the Tier-1 TTL cache)."""
        return tuple(service.name for service in self.list_all())

    @staticmethod
    def invalidate_catalog_cache() -> None:
        """Clear the cached service catalog (call when services are added or modified)."""
        service_catalog_cache.clear()

    def find_by_name(
        self,
        requested_service_name: str,
    ) -> tuple[Optional[Service], tuple[str, ...]]:
        """Exact case-insensitive catalog lookup; returns valid choices on a miss."""
        services = self.list_all()
        target = requested_service_name.strip().lower()
        for service in services:
            if service.name.strip().lower() == target:
                return service, ()
        return None, tuple(service.name for service in services)
