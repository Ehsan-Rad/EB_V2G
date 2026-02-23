# Electric Fleet Charge Scheduling V2G

Description

## Dependencies

pandas 2.3.3

numpy 2.2.6

openpyxl 3.1.5

gurobipy 13.0.1

rainflow 3.2.0

## License:

The optimization problem is written for the Gurobi solver, and you required to provide the Gurobi license as a json file as

{

"WLSACCESSID": "...",

"WLSSECRET": "...",

"LICENSEID": ...

}

The directory of this file should be provided as part of the ***fleet_scheduler*** class in V2G.py
