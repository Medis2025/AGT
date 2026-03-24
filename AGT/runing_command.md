
# running coomand

## export the father path of the AGT project

```
export PYTHONPATH=/cluster/home/gw/Backend_project:$PYTHONPATH

```


## export the deepseek api key 
```
export DEEPSEEK_API_KEY="xxx"
```

## activate conda 

```
conda activate agt
```

## uVicorn startup

```
uvicorn app.main:app --host 0.0.0.0 --port 8009 --reload
```

