"""What each token of an episode is.

Observation text carries three of the roles as character spans (simulator/render.py); `action`
covers model-generated tokens. ECHO trains on all observation tokens. The roles exist to score the
predictable ones separately, since most of an observation can repeat what the agent just wrote.
"""

ACTION = "action"
ENV_PREDICTABLE = "env_predictable"
ENV_TRIVIAL = "env_trivial"
ENV_UNPREDICTABLE = "env_unpredictable"
OBSERVATION_ROLES = (ENV_PREDICTABLE, ENV_TRIVIAL, ENV_UNPREDICTABLE)
