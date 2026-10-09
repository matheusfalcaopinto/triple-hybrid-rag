"""
CRM Knowledge Base Tools

Provides tools for searching and managing company knowledge base in Supabase.
"""

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

from voice_agent.tools._crm_scope import (
    CRM_SCOPE_UNCONFIGURED,
    CrmScopeError,
    ResolvedCrmScope,
    crm_scope_error_result,
    require_crm_scope,
)

from ..utils.db import get_supabase_client

logger = logging.getLogger(__name__)

_KNOWLEDGE_SELECT_FIELDS = (
    "id, category, title, content, keywords, source_document, created_at, updated_at, "
    "access_count"
)


def _postgrest_logic_like_literal(value: str) -> str:
    """Return a quoted PostgREST logic-tree ILIKE literal for a user search term."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace('"', '\\"')
    )
    return f'"%{escaped}%"'


def _is_unconfigured_knowledge_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        isinstance(exc, CrmScopeError)
        and exc.code == CRM_SCOPE_UNCONFIGURED
    ) or isinstance(exc, (ImportError, RuntimeError)) and (
        "not configured" in message
        or "missing config" in message
        or "not installed" in message
    )


def _knowledge_unconfigured_result(
    *,
    query: str = "",
    category: str | None = None,
) -> Dict[str, Any]:
    return {
        "success": True,
        "query": query,
        "category": category,
        "result_count": 0,
        "search_type": "direct_lookup",
        "provider_available": False,
        "message": "Knowledge search is not configured yet.",
        "error": CRM_SCOPE_UNCONFIGURED,
        "results": [],
    }


def search_knowledge_base(
    query: str,
    category: Optional[str] = None,
    limit: int = 5,
    use_hybrid: bool = True,
    *,
    _crm_scope: ResolvedCrmScope | None = None,
) -> Dict[str, Any]:
    """
    Search the knowledge base using a direct text/category lookup.
    """
    _ = use_hybrid

    try:
        scope = require_crm_scope(_crm_scope)
        supabase = get_supabase_client()

        search_query = (
            supabase.table("knowledge_base")
            .select(_KNOWLEDGE_SELECT_FIELDS)
            .eq("org_id", str(scope.org_id))
        )

        if category:
            search_query = search_query.eq("category", category)

        if query.strip():
            search_literal = _postgrest_logic_like_literal(query)
            search_filter = (
                f"title.ilike.{search_literal},"
                f"content.ilike.{search_literal},"
                f"keywords.ilike.{search_literal}"
            )
            search_query = search_query.or_(search_filter)

        response = search_query.order("access_count", desc=True).limit(limit).execute()
        rows = response.data or []

        results = []
        for index, row in enumerate(rows, start=1):
            results.append(
                {
                    "kb_id": row["id"],
                    "category": row["category"],
                    "title": row["title"],
                    "content": row["content"],
                    "keywords": row["keywords"],
                    "source_document": row["source_document"],
                    "access_count": row["access_count"],
                    "relevance_rank": index,
                }
            )

        return {
            "success": True,
            "query": query,
            "category": category,
            "result_count": len(results),
            "search_type": "direct_lookup",
            "provider_available": True,
            "message": (
                "No knowledge base entries found for the requested query."
                if not results
                else "Knowledge search completed."
            ),
            "results": results,
        }
    except CrmScopeError as exc:
        if exc.code != CRM_SCOPE_UNCONFIGURED:
            return crm_scope_error_result(exc)
        logger.warning("Knowledge search unavailable: %s", exc)
        return _knowledge_unconfigured_result(query=query, category=category)
    except Exception as exc:
        if _is_unconfigured_knowledge_error(exc):
            logger.warning("Knowledge search unavailable: %s", exc)
            return _knowledge_unconfigured_result(query=query, category=category)

        logger.error("Knowledge search failed: %s", exc)
        return {
            "success": False,
            "query": query,
            "category": category,
            "result_count": 0,
            "search_type": "direct_lookup",
            "provider_available": False,
            "error": f"Database error: {exc}",
            "results": [],
        }


def get_knowledge_by_category(
    category: str,
    limit: int = 10,
    *,
    _crm_scope: ResolvedCrmScope | None = None,
) -> Dict[str, Any]:
    """
    Get all knowledge base entries in a specific category.

    Args:
        category: Category to retrieve (pricing, technical, faq, product, etc.)
        limit: Maximum number of entries to return (default 10)

    Returns:
        List of knowledge base entries in the category
    """
    try:
        scope = require_crm_scope(_crm_scope)
    except CrmScopeError as exc:
        return crm_scope_error_result(exc)

    try:
        supabase = get_supabase_client()

        response = (
            supabase.table("knowledge_base")
            .select(_KNOWLEDGE_SELECT_FIELDS)
            .eq("org_id", str(scope.org_id))
            .eq("category", category)
            .order("access_count", desc=True)
            .limit(limit)
            .execute()
        )

        results = []
        for row in response.data:
            results.append({
                "kb_id": row["id"],
                "category": row["category"],
                "title": row["title"],
                "content": row["content"],
                "keywords": row["keywords"],
                "source_document": row["source_document"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "access_count": row["access_count"],
            })

        return {
            "success": True,
            "category": category,
            "result_count": len(results),
            "results": results,
        }

    except Exception as e:
        logger.error(f"Error fetching knowledge by category: {e}")
        return {
            "error": f"Database error: {str(e)}",
            "category": category,
        }


def get_knowledge_by_id(
    kb_id: str,
    *,
    _crm_scope: ResolvedCrmScope | None = None,
) -> Dict[str, Any]:
    """
    Get a specific knowledge base entry by ID.

    Args:
        kb_id: Knowledge base entry UUID

    Returns:
        Knowledge base entry details
    """
    try:
        scope = require_crm_scope(_crm_scope)
    except CrmScopeError as exc:
        return crm_scope_error_result(exc)

    try:
        supabase = get_supabase_client()

        response = (
            supabase.table("knowledge_base")
            .select("*")
            .eq("id", kb_id)
            .eq("org_id", str(scope.org_id))
            .execute()
        )

        if response.data:
            row = response.data[0]
            # Increment access count
            # Access count updates can be re-enabled when the Supabase RPC contract is finalized.

            return {
                "found": True,
                "kb_id": row["id"],
                "category": row["category"],
                "title": row["title"],
                "content": row["content"],
                "keywords": row["keywords"],
                "source_document": row["source_document"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "access_count": row["access_count"],
            }
        else:
            return {
                "found": False,
                "message": f"No knowledge base entry found with kb_id: {kb_id}",
                "kb_id": kb_id,
            }

    except Exception as e:
        logger.error(f"Error fetching knowledge by ID: {e}")
        return {
            "error": f"Database error: {str(e)}",
            "kb_id": kb_id,
        }


def add_knowledge_item(
    category: str,
    content: str,
    title: Optional[str] = None,
    keywords: Optional[str] = None,
    source_document: Optional[str] = None,
    *,
    _crm_scope: ResolvedCrmScope | None = None,
) -> Dict[str, Any]:
    """
    Add a new entry to the knowledge base.

    Args:
        category: Category (pricing, technical, faq, product, etc.)
        content: Full content/answer
        title: Title of the knowledge base entry (optional; derived from content when omitted)
        keywords: Space-separated keywords for search (optional)
        source_document: Source document name if imported (optional)

    Returns:
        Created knowledge base entry details
    """
    try:
        scope = require_crm_scope(_crm_scope)
    except CrmScopeError as exc:
        return crm_scope_error_result(exc)

    try:
        supabase = get_supabase_client()

        content_head = content.strip().splitlines()
        derived_title = (
            title.strip()
            if title and title.strip()
            else (content_head[0][:120] if content_head else "")
        )
        if not derived_title:
            derived_title = "Knowledge item"

        kb_id = str(uuid.uuid4())

        data = {
            "id": kb_id,
            "org_id": str(scope.org_id),
            "category": category,
            "title": derived_title,
            "content": content,
            "keywords": keywords,
            "source_document": source_document,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }

        # Remove None
        data = {k: v for k, v in data.items() if v is not None}

        supabase.table("knowledge_base").insert(data).execute()

        return {
            "success": True,
            "kb_id": kb_id,
            "category": category,
            "title": derived_title,
            "message": "Knowledge base entry created successfully",
        }

    except Exception as e:
        logger.error(f"Error adding knowledge item: {e}")
        return {
            "error": f"Database error: {str(e)}",
            "category": category,
            "title": title,
        }


def update_knowledge_item(
    kb_id: str,
    title: Optional[str] = None,
    content: Optional[str] = None,
    keywords: Optional[str] = None,
    category: Optional[str] = None,
    *,
    _crm_scope: ResolvedCrmScope | None = None,
) -> Dict[str, Any]:
    """
    Update an existing knowledge base entry.

    Args:
        kb_id: Knowledge base entry UUID
        title: New title (optional)
        content: New content (optional)
        keywords: New keywords (optional)
        category: New category (optional)

    Returns:
        Success confirmation
    """
    try:
        scope = require_crm_scope(_crm_scope)
    except CrmScopeError as exc:
        return crm_scope_error_result(exc)

    try:
        supabase = get_supabase_client()

        updates = {}
        if title is not None:
            updates["title"] = title
        if content is not None:
            updates["content"] = content
        if keywords is not None:
            updates["keywords"] = keywords
        if category is not None:
            updates["category"] = category

        if not updates:
            return {
                "success": False,
                "message": "No fields to update",
                "kb_id": kb_id,
            }

        updates["updated_at"] = datetime.now().isoformat()

        response = (
            supabase.table("knowledge_base")
            .update(updates)
            .eq("id", kb_id)
            .eq("org_id", str(scope.org_id))
            .execute()
        )

        if response.data:
            return {
                "success": True,
                "kb_id": kb_id,
                "message": "Knowledge base entry updated successfully",
            }
        else:
            return {
                "success": False,
                "message": f"No knowledge base entry found with kb_id: {kb_id}",
                "kb_id": kb_id,
            }

    except Exception as e:
        logger.error(f"Error updating knowledge item: {e}")
        return {
            "error": f"Database error: {str(e)}",
            "kb_id": kb_id,
        }


def delete_knowledge_item(
    kb_id: str,
    *,
    _crm_scope: ResolvedCrmScope | None = None,
) -> Dict[str, Any]:
    """
    Delete a knowledge base entry.

    Args:
        kb_id: Knowledge base entry UUID to delete

    Returns:
        Success confirmation
    """
    try:
        scope = require_crm_scope(_crm_scope)
    except CrmScopeError as exc:
        return crm_scope_error_result(exc)

    try:
        supabase = get_supabase_client()
        org_id = str(scope.org_id)

        # Verify exists
        check = (
            supabase.table("knowledge_base")
            .select("id")
            .eq("id", kb_id)
            .eq("org_id", org_id)
            .execute()
        )
        if not check.data:
            return {
                "success": False,
                "message": f"No knowledge base entry found with kb_id: {kb_id}",
                "kb_id": kb_id,
            }

        supabase.table("knowledge_base").delete().eq("id", kb_id).eq("org_id", org_id).execute()

        return {
            "success": True,
            "kb_id": kb_id,
            "message": "Knowledge base entry deleted",
        }

    except Exception as e:
        logger.error(f"Error deleting knowledge item: {e}")
        return {
            "error": f"Database error: {str(e)}",
            "kb_id": kb_id,
        }


def list_categories(
    *,
    _crm_scope: ResolvedCrmScope | None = None,
) -> Dict[str, Any]:
    """
    List all available knowledge base categories with entry counts.

    Returns:
        List of categories with entry counts
    """
    try:
        scope = require_crm_scope(_crm_scope)
    except CrmScopeError as exc:
        return crm_scope_error_result(exc)

    try:
        supabase = get_supabase_client()

        # Group by category. Supabase client doesn't support GROUP BY easily.
        # We fetch all categories and count in python, or use an RPC if available.
        # For small KB, python is fine.
        response = (
            supabase.table("knowledge_base")
            .select("category")
            .eq("org_id", str(scope.org_id))
            .execute()
        )

        counts: Dict[str, int] = {}
        for row in response.data:
            cat = row["category"]
            counts[cat] = counts.get(cat, 0) + 1

        categories: list[Dict[str, Any]] = [
            {"category": cat, "entry_count": count} for cat, count in counts.items()
        ]
        categories.sort(key=lambda x: x["entry_count"], reverse=True)

        return {
            "success": True,
            "category_count": len(categories),
            "categories": categories,
        }

    except Exception as e:
        logger.error(f"Error listing categories: {e}")
        return {
            "error": f"Database error: {str(e)}",
        }


TOOL_DEFINITIONS = [
    {
        "name": "search_knowledge_base",
        "description": (
            "Search the knowledge base for answers to customer questions using "
            "direct text/category lookup. The legacy use_hybrid parameter is "
            "accepted for compatibility but ignored."
        ),
        "parameters": {
            "query": {
                "type": "string",
                "description": "Search query describing the customer's question",
            },
            "category": {
                "type": "string",
                "description": "Filter by category (pricing, technical, faq, product, etc.)",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results to return (default 5)",
            },
            "use_hybrid": {
                "type": "boolean",
                "description": "Deprecated compatibility flag; ignored.",
            },
        },
        "required": ["query"],
        "handler": search_knowledge_base,
    },
    {
        "name": "get_knowledge_by_category",
        "description": (
            "Retrieve all entries in a category such as pricing, FAQ, or "
            "product details."
        ),
        "parameters": {
            "category": {
                "type": "string",
                "description": "Category to retrieve (pricing, technical, faq, etc.)",
            },
        },
        "required": ["category"],
        "handler": get_knowledge_by_category,
    },
    {
        "name": "get_knowledge_by_id",
        "description": (
            "Fetch a specific knowledge base entry by its identifier when a "
            "precise answer is needed."
        ),
        "parameters": {
            "kb_id": {
                "type": "string",
                "description": "Knowledge base entry UUID",
            },
        },
        "required": ["kb_id"],
        "handler": get_knowledge_by_id,
    },
    {
        "name": "add_knowledge_item",
        "description": (
            "Add a new knowledge entry so fresh company or product information "
            "is searchable."
        ),
        "parameters": {
            "category": {
                "type": "string",
                "description": "Category (pricing, technical, faq, product, etc.)",
            },
            "title": {
                "type": "string",
                "description": "Optional title; if omitted, a title is derived from content.",
            },
            "content": {
                "type": "string",
                "description": "Full content or answer",
            },
            "keywords": {
                "type": "string",
                "description": "Space-separated keywords for search (optional)",
            },
            "source_document": {
                "type": "string",
                "description": "Source document name if imported (optional)",
            },
        },
        "required": ["category", "content"],
        "handler": add_knowledge_item,
    },
    {
        "name": "update_knowledge_item",
        "description": (
            "Update an existing knowledge entry and refresh the search index "
            "to reflect changes."
        ),
        "parameters": {
            "kb_id": {
                "type": "string",
                "description": "Knowledge base entry UUID",
            },
            "content": {
                "type": "string",
                "description": "New content (optional)",
            },
            "keywords": {
                "type": "string",
                "description": "New keywords (optional)",
            },
            "category": {
                "type": "string",
                "description": "New category (optional)",
            },
        },
        "required": ["kb_id"],
        "handler": update_knowledge_item,
    },
    {
        "name": "delete_knowledge_item",
        "description": (
            "Delete a knowledge base entry and remove it from the full-text "
            "search index."
        ),
        "parameters": {
            "kb_id": {
                "type": "string",
                "description": "Knowledge base entry UUID to delete",
            },
        },
        "required": ["kb_id"],
        "handler": delete_knowledge_item,
    },
    {
        "name": "list_categories",
        "description": (
            "List knowledge base categories along with entry counts to see "
            "which topics are covered."
        ),
        "parameters": {},
        "handler": list_categories,
    },
]
