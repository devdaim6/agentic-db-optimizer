from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class QueryContext(BaseModel):
    """Context gathered about the query and its environment."""
    schema_details: str = Field(..., description="The relevant schema definitions for the queried tables.")
    baseline_plan: List[Dict[str, Any]] = Field(..., description="The baseline JSON execution plan for the target query.")
    existing_indexes: str = Field("", description="The existing index definitions for the queried tables.")
    table_statistics: str = Field("", description="Estimated table statistics (row count, size) for the queried tables.")

class OptimizationResult(BaseModel):
    """The final result containing the best optimization found."""
    winning_ddl: Optional[str] = Field(..., description="The validated DDL statement that optimized the query, if any.")
    rollback_script: Optional[str] = Field(None, description="The SQL statement to rollback the winning DDL.")
    baseline_execution_time_ms: float = Field(..., description="Execution time before optimization.")
    optimized_execution_time_ms: Optional[float] = Field(..., description="Execution time after optimization.")
    performance_gain_percent: Optional[float] = Field(..., description="The percentage improvement.")
    justification: str = Field(..., description="Explanation of the bottleneck and how the proposed change resolves it.")
    migration_script: str = Field(..., description="Ready-to-use SQL migration script.")
