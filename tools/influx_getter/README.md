### Secret passwords and tokens

Secrets (passwords and tokens) should be saved in ```./secrets.json``` file similar to this:

```json
{
    "Influx_Token" : "",  
    "Influx_Username" : "", 
    "Influx_Password" : ""
}
```

If the secrets file is not created, the ```interactive``` mode of running the [secrets_finder](./secrets_finder.py) is possible. In that case, the program will ask user for credentials and create a ```./secrets.json``` file. 