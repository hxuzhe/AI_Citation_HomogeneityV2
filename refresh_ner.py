import run_stage
from src.feature_engineering import static
from src.common import FEATURES,frame,parquet
old=frame(FEATURES,"query_features")[["query_id","topic"]]
current=static().merge(old,on="query_id",validate="one_to_one")
parquet(FEATURES,"query_features",current)
print("NER observations",current.named_entities.notna().sum())
