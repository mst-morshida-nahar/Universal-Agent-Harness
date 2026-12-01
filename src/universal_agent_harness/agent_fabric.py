"""Durable SQLite-backed agent messaging and task handoff."""
from __future__ import annotations
import json,os,sqlite3,uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime,timezone
from pathlib import Path
from typing import Any,Iterator
@dataclass(frozen=True,slots=True)
class AgentMessage:
 message_id:str; sender:str; recipient:str; kind:str; payload:dict[str,Any]; correlation_id:str; status:str; created_at:str
class PersistentMessageBus:
 """Persistent local mailbox; correlated history survives process restarts."""
 def __init__(self,database:str|Path|None=None):
  self.database=str(database or os.environ.get("AGENT_FABRIC_DB",".agent_fabric/messages.sqlite3"))
  if self.database!=":memory:": Path(self.database).expanduser().parent.mkdir(parents=True,exist_ok=True)
  with self._db() as db:
   db.execute("""CREATE TABLE IF NOT EXISTS agent_messages(message_id TEXT PRIMARY KEY,sender TEXT NOT NULL,recipient TEXT NOT NULL,kind TEXT NOT NULL CHECK(kind IN ('message','task','result','event')),payload_json TEXT NOT NULL,correlation_id TEXT NOT NULL,status TEXT NOT NULL CHECK(status IN ('pending','claimed','acknowledged')),created_at TEXT NOT NULL,claimed_by TEXT,acknowledged_at TEXT)""")
   db.execute("CREATE INDEX IF NOT EXISTS idx_agent_inbox ON agent_messages(recipient,status,created_at)")
   db.execute("CREATE INDEX IF NOT EXISTS idx_agent_correlation ON agent_messages(correlation_id,created_at)")
   db.execute("""CREATE TABLE IF NOT EXISTS agent_workflows(
    correlation_id TEXT PRIMARY KEY,workflow TEXT NOT NULL,objective TEXT NOT NULL,
    plan_json TEXT NOT NULL,status TEXT NOT NULL,updated_at TEXT NOT NULL)""")
   db.execute("""CREATE TABLE IF NOT EXISTS agent_workflow_steps(
    correlation_id TEXT NOT NULL,step_id TEXT NOT NULL,agent TEXT NOT NULL,
    task TEXT NOT NULL,status TEXT NOT NULL,content TEXT,error_type TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,updated_at TEXT NOT NULL,
    PRIMARY KEY(correlation_id,step_id),
    FOREIGN KEY(correlation_id) REFERENCES agent_workflows(correlation_id))""")
 @contextmanager
 def _db(self)->Iterator[sqlite3.Connection]:
  db=sqlite3.connect(self.database,timeout=10,isolation_level=None); db.row_factory=sqlite3.Row
  if self.database!=":memory:": db.execute("PRAGMA journal_mode=WAL")
  try: yield db
  finally: db.close()
 @staticmethod
 def _convert(r): return AgentMessage(r["message_id"],r["sender"],r["recipient"],r["kind"],json.loads(r["payload_json"]),r["correlation_id"],r["status"],r["created_at"])
 def send(self,*,sender:str,recipient:str,payload:dict[str,Any],kind:str="message",correlation_id:str|None=None):
  if not sender.strip() or not recipient.strip(): raise ValueError("sender and recipient are required")
  if kind not in {"message","task","result","event"}: raise ValueError(f"unsupported kind: {kind}")
  mid=str(uuid.uuid4()); cid=correlation_id or str(uuid.uuid4()); now=datetime.now(timezone.utc).isoformat()
  encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False)
  with self._db() as db:
   db.execute("INSERT INTO agent_messages(message_id,sender,recipient,kind,payload_json,correlation_id,status,created_at) VALUES(?,?,?,?,?,?,?,?)",(mid,sender,recipient,kind,encoded,cid,"pending",now))
   row=db.execute("SELECT * FROM agent_messages WHERE message_id=?",(mid,)).fetchone()
  return self._convert(row)
 def inbox(self,recipient:str,*,include_acknowledged:bool=False,limit:int=100):
  clause="" if include_acknowledged else "AND status!='acknowledged'"
  with self._db() as db: rows=db.execute(f"SELECT * FROM agent_messages WHERE recipient=? {clause} ORDER BY created_at,message_id LIMIT ?",(recipient,max(1,min(limit,1000)))).fetchall()
  return tuple(self._convert(r) for r in rows)
 def claim_next(self,recipient:str,*,worker_id:str):
  if not worker_id.strip(): raise ValueError("worker_id is required")
  with self._db() as db:
   db.execute("BEGIN IMMEDIATE")
   row=db.execute("SELECT * FROM agent_messages WHERE recipient=? AND status='pending' ORDER BY created_at,message_id LIMIT 1",(recipient,)).fetchone()
   if row is None: db.commit(); return None
   db.execute("UPDATE agent_messages SET status='claimed',claimed_by=? WHERE message_id=? AND status='pending'",(worker_id,row["message_id"]))
   claimed=db.execute("SELECT * FROM agent_messages WHERE message_id=?",(row["message_id"],)).fetchone(); db.commit()
  return self._convert(claimed)
 def claim_message(self,message_id:str,*,worker_id:str):
  """Atomically claim one exact pending message without consuming older work."""
  if not worker_id.strip(): raise ValueError("worker_id is required")
  with self._db() as db:
   db.execute("BEGIN IMMEDIATE")
   result=db.execute("UPDATE agent_messages SET status='claimed',claimed_by=? WHERE message_id=? AND status='pending'",(worker_id,message_id))
   if result.rowcount!=1:
    db.commit(); return None
   row=db.execute("SELECT * FROM agent_messages WHERE message_id=?",(message_id,)).fetchone()
   db.commit()
  return self._convert(row)
 def acknowledge(self,message_id:str,*,worker_id:str):
  with self._db() as db:
   result=db.execute("UPDATE agent_messages SET status='acknowledged',acknowledged_at=? WHERE message_id=? AND status='claimed' AND claimed_by=?",(datetime.now(timezone.utc).isoformat(),message_id,worker_id))
   return result.rowcount==1

 def start_workflow(self,*,correlation_id:str,workflow:str,objective:str,plan_json:str):
  """Create a durable workflow checkpoint or verify an existing identity."""
  now=datetime.now(timezone.utc).isoformat()
  with self._db() as db:
   row=db.execute("SELECT workflow,objective,plan_json FROM agent_workflows WHERE correlation_id=?",(correlation_id,)).fetchone()
   if row is not None:
    if (row["workflow"],row["objective"],row["plan_json"])!=(workflow,objective,plan_json):
     raise ValueError("workflow checkpoint does not match the supplied plan and objective")
    return False
   db.execute("INSERT INTO agent_workflows(correlation_id,workflow,objective,plan_json,status,updated_at) VALUES(?,?,?,?,?,?)",(correlation_id,workflow,objective,plan_json,"running",now))
  return True
 def save_workflow_step(self,*,correlation_id:str,step_id:str,agent:str,task:str,status:str,content:str|None=None,error_type:str|None=None,attempts:int=0):
  if status not in {"pending","running","completed","failed"}: raise ValueError(f"unsupported workflow step status: {status}")
  now=datetime.now(timezone.utc).isoformat()
  with self._db() as db:
   db.execute("""INSERT INTO agent_workflow_steps(correlation_id,step_id,agent,task,status,content,error_type,attempts,updated_at)
    VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(correlation_id,step_id) DO UPDATE SET
    agent=excluded.agent,task=excluded.task,status=excluded.status,content=excluded.content,
    error_type=excluded.error_type,attempts=excluded.attempts,updated_at=excluded.updated_at""",
    (correlation_id,step_id,agent,task,status,content,error_type,attempts,now))
   db.execute("UPDATE agent_workflows SET updated_at=? WHERE correlation_id=?",(now,correlation_id))
 def load_workflow(self,correlation_id:str):
  with self._db() as db:
   workflow=db.execute("SELECT * FROM agent_workflows WHERE correlation_id=?",(correlation_id,)).fetchone()
   if workflow is None: return None
   rows=db.execute("SELECT * FROM agent_workflow_steps WHERE correlation_id=? ORDER BY updated_at,step_id",(correlation_id,)).fetchall()
  return {"correlation_id":workflow["correlation_id"],"workflow":workflow["workflow"],
   "objective":workflow["objective"],"plan_json":workflow["plan_json"],"status":workflow["status"],
   "steps":{row["step_id"]:{"agent":row["agent"],"task":row["task"],"status":row["status"],
    "content":row["content"],"error_type":row["error_type"],"attempts":row["attempts"]} for row in rows}}
 def finish_workflow(self,correlation_id:str,*,status:str):
  if status not in {"completed","failed"}: raise ValueError(f"unsupported workflow status: {status}")
  with self._db() as db:
   result=db.execute("UPDATE agent_workflows SET status=?,updated_at=? WHERE correlation_id=?",
    (status,datetime.now(timezone.utc).isoformat(),correlation_id))
   return result.rowcount==1
 def history(self,correlation_id:str):
  with self._db() as db: rows=db.execute("SELECT * FROM agent_messages WHERE correlation_id=? ORDER BY created_at,message_id",(correlation_id,)).fetchall()
  return tuple(self._convert(r) for r in rows)
