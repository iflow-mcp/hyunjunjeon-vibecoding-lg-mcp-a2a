"""All-Search MCP Server: LangConnect(벡터 검색)와 Tavily(웹 검색)를 통합하는 MCP 서버"""
import os
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
import asyncio
import httpx
import sys

from mcp.server import Server
from mcp.types import Tool, TextContent
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# 환경 변수 로드
load_dotenv()

# 설정
LANGCONNECT_API_URL = os.getenv("LANGCONNECT_API_URL", "http://localhost:8080")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
TAVILY_API_URL = "https://api.tavily.com/search"


class SearchResult(BaseModel):
    """검색 결과 모델"""
    title: str = Field(description="제목")
    content: str = Field(description="내용")
    url: Optional[str] = Field(default=None, description="URL")
    source: str = Field(description="출처 (web/vector)")
    score: float = Field(description="관련성 점수")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="추가 메타데이터")


class VectorSearchParams(BaseModel):
    """벡터 검색 파라미터"""
    query: str = Field(description="검색 쿼리")
    collection: str = Field(default="default", description="컬렉션 이름")
    top_k: int = Field(default=5, description="반환할 결과 수")


class WebSearchParams(BaseModel):
    """웹 검색 파라미터"""
    query: str = Field(description="검색 쿼리")
    max_results: int = Field(default=5, description="최대 결과 수")
    search_depth: str = Field(default="basic", description="검색 깊이 (basic/advanced)")


async def _search_vector_impl(
    query: str,
    collection: str = "default",
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """벡터 검색 내부 구현"""
    try:
        async with httpx.AsyncClient() as client:
            # LangConnect API 호출
            response = await client.post(
                f"{LANGCONNECT_API_URL}/collections/{collection}/search",
                json={
                    "query": query,
                    "top_k": top_k,
                    "metadata_filter": {}
                }
            )

            if response.status_code != 200:
                return [{
                    "error": f"LangConnect API error: {response.status_code}",
                    "message": response.text
                }]

            data = response.json()
            results = []

            # 결과 포맷팅
            for item in data.get("results", []):
                result = SearchResult(
                    title=item.get("metadata", {}).get("title", "제목 없음"),
                    content=item.get("content", ""),
                    source="vector",
                    score=item.get("score", 0.0),
                    metadata={
                        "collection": collection,
                        "document_id": item.get("id", ""),
                        "created_at": item.get("metadata", {}).get("created_at", "")
                    }
                )
                results.append(result.dict())

            return results

    except httpx.ConnectError:
        return [{
            "error": "LangConnect 서버에 연결할 수 없습니다",
            "message": f"URL: {LANGCONNECT_API_URL}"
        }]
    except Exception as e:
        return [{
            "error": "벡터 검색 중 오류 발생",
            "message": str(e)
        }]


async def _search_web_impl(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic"
) -> List[Dict[str, Any]]:
    """웹 검색 내부 구현"""
    if not TAVILY_API_KEY:
        return [{
            "error": "Tavily API 키가 설정되지 않았습니다",
            "message": "환경 변수 TAVILY_API_KEY를 설정하세요"
        }]

    try:
        async with httpx.AsyncClient() as client:
            # Tavily API 호출
            response = await client.post(
                TAVILY_API_URL,
                json={
                    "api_key": TAVILY_API_KEY,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": search_depth,
                    "include_answer": True,
                    "include_raw_content": False
                }
            )

            if response.status_code != 200:
                return [{
                    "error": f"Tavily API error: {response.status_code}",
                    "message": response.text
                }]

            data = response.json()
            results = []

            # 결과 포맷팅
            for item in data.get("results", []):
                result = SearchResult(
                    title=item.get("title", ""),
                    content=item.get("content", ""),
                    url=item.get("url", ""),
                    source="web",
                    score=item.get("score", 0.0),
                    metadata={
                        "published_date": item.get("published_date", ""),
                        "search_date": datetime.now().isoformat()
                    }
                )
                results.append(result.dict())

            # Tavily의 AI 생성 답변도 포함
            if data.get("answer"):
                results.insert(0, {
                    "title": "AI 생성 답변",
                    "content": data["answer"],
                    "source": "web",
                    "score": 1.0,
                    "metadata": {"type": "ai_answer"}
                })

            return results

    except httpx.ConnectError:
        return [{
            "error": "Tavily API에 연결할 수 없습니다",
            "message": "인터넷 연결을 확인하세요"
        }]
    except Exception as e:
        return [{
            "error": "웹 검색 중 오류 발생",
            "message": str(e)
        }]


# MCP 서버 인스턴스 생성
mcp = Server("all-search-mcp")


@mcp.list_tools()
async def list_tools() -> List[Tool]:
    """사용 가능한 도구 목록 반환"""
    return [
        Tool(
            name="search_vector",
            description="LangConnect를 통한 벡터 데이터베이스 검색",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "검색 쿼리"
                    },
                    "collection": {
                        "type": "string",
                        "description": "검색할 컬렉션 이름",
                        "default": "default"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "반환할 최대 결과 수",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="search_web",
            description="Tavily API를 통한 웹 검색",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "검색 쿼리"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "최대 결과 수",
                        "default": 5
                    },
                    "search_depth": {
                        "type": "string",
                        "description": "검색 깊이 (basic/advanced)",
                        "default": "basic"
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="search_all",
            description="벡터 검색과 웹 검색을 동시에 수행하는 통합 검색",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "검색 쿼리"
                    },
                    "collection": {
                        "type": "string",
                        "description": "벡터 검색에 사용할 컬렉션",
                        "default": "default"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "각 검색 유형별 최대 결과 수",
                        "default": 10
                    }
                },
                "required": ["query"]
            }
        )
    ]


@mcp.call_tool()
async def call_tool(name: str, arguments: dict) -> List[TextContent]:
    """도구 호출 처리"""
    if name == "search_vector":
        query = arguments.get("query", "")
        collection = arguments.get("collection", "default")
        top_k = arguments.get("top_k", 5)
        results = await _search_vector_impl(query, collection, top_k)
        return [TextContent(type="text", text=json.dumps(results, ensure_ascii=False, indent=2))]
    
    elif name == "search_web":
        query = arguments.get("query", "")
        max_results = arguments.get("max_results", 5)
        search_depth = arguments.get("search_depth", "basic")
        results = await _search_web_impl(query, max_results, search_depth)
        return [TextContent(type="text", text=json.dumps(results, ensure_ascii=False, indent=2))]
    
    elif name == "search_all":
        query = arguments.get("query", "")
        collection = arguments.get("collection", "default")
        max_results = arguments.get("max_results", 10)
        
        # 병렬로 두 검색 실행
        vector_task = _search_vector_impl(query, collection, max_results)
        web_task = _search_web_impl(query, max_results)
        
        vector_results, web_results = await asyncio.gather(
            vector_task, web_task, return_exceptions=True
        )
        
        # 에러 처리
        if isinstance(vector_results, Exception):
            vector_results = [{
                "error": "벡터 검색 실패",
                "message": str(vector_results)
            }]
        
        if isinstance(web_results, Exception):
            web_results = [{
                "error": "웹 검색 실패",
                "message": str(web_results)
            }]
        
        result = {
            "vector": vector_results,
            "web": web_results,
            "query": query,
            "timestamp": datetime.now().isoformat()
        }
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]
    
    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


def main():
    """MCP服务器主入口函数"""
    # 서버 실행
    print("All-Search MCP Server 시작...", file=sys.stderr)
    print(f"LangConnect URL: {LANGCONNECT_API_URL}", file=sys.stderr)
    print(f"Tavily API: {'구성됨' if TAVILY_API_KEY else '구성 안됨'}", file=sys.stderr)

    # stdio transport 사용
    from mcp.server.stdio import stdio_server
    import asyncio
    
    async def run():
        async with stdio_server() as (read_stream, write_stream):
            await mcp.run(
                read_stream,
                write_stream,
                mcp.create_initialization_options()
            )
    
    asyncio.run(run())


if __name__ == "__main__":
    main()