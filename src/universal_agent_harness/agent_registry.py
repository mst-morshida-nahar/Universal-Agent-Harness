"""Load and validate the 100-agent specialist catalog."""
from __future__ import annotations
import hashlib,json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
class AgentCatalogError(ValueError): """Invalid or duplicate agent profile."""
@dataclass(frozen=True,slots=True)
class AgentIdentity:
 agent_id:str; slug:str; name:str; domain:str; mission:str; core_skills:tuple[str,...]; specialist_skills:tuple[str,...]; communication:dict[str,Any]; execution:dict[str,Any]; fingerprint:str
class UniversalAgentRegistry:
 def __init__(self,agents:tuple[AgentIdentity,...]):
  self._agents={a.slug:a for a in agents}
  if len(self._agents)!=len(agents): raise AgentCatalogError("duplicate slug")
  if len({a.agent_id for a in agents})!=len(agents): raise AgentCatalogError("duplicate agent ID")
  if len({a.fingerprint for a in agents})!=len(agents): raise AgentCatalogError("duplicate profile fingerprint")
 @classmethod
 def load(cls,path:str|Path|None=None):
  source=Path(path) if path else Path(__file__).resolve().parents[2]/"agents"/"catalog.json"
  raw=json.loads(source.read_text(encoding="utf-8")); common=set(raw["common_skill_contract"]); profiles=raw.get("agents")
  if not isinstance(profiles,list): raise AgentCatalogError("agents must be a list")
  loaded=[]
  for p in profiles:
   skills=tuple(p.get("core_skills",()))
   if not common.issubset(skills): raise AgentCatalogError(f"missing common skills: {p.get('slug')}")
   canonical=json.dumps(p,sort_keys=True,separators=(",",":"),ensure_ascii=False)
   loaded.append(AgentIdentity(p["id"],p["slug"],p["name"],p["domain"],p["mission"],skills,tuple(p["specialist_skills"]),dict(p["communication"]),dict(p["execution"]),hashlib.sha256(canonical.encode()).hexdigest()))
  return cls(tuple(loaded))
 def get(self,slug:str):
  try:return self._agents[slug]
  except KeyError as exc:raise KeyError(f"unknown agent: {slug}") from exc
 def all(self): return tuple(self._agents[k] for k in sorted(self._agents))
 def __len__(self): return len(self._agents)
