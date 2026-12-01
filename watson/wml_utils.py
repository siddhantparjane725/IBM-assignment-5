"""Helpers for IBM Watson Machine Learning (watsonx.ai Runtime) deployment.

NOTE: these scripts need a real IBM Cloud account, API key and deployment space, so they could
not be executed in the environment where this project was generated. Follow
docs/WATSON_DEPLOYMENT_GUIDE.md and fix any version-specific names for your account.
"""
import os

from ibm_watsonx_ai import APIClient, Credentials


def get_client() -> APIClient:
    client = APIClient(Credentials(url=os.environ["WML_URL"], api_key=os.environ["WML_API_KEY"]))
    client.set.default_space(os.environ["WML_SPACE_ID"])
    return client


def find_deployment_id(client: APIClient, name: str):
    for d in client.deployments.get_details().get("resources", []):
        if d["metadata"]["name"] == name:
            return d["metadata"]["id"]
    return None


def store_model(client: APIClient, pipeline, X, y, name: str, description: str = "") -> str:
    """Upload a fitted scikit-learn Pipeline to the WML repository, return its asset id."""
    sw_id = client.software_specifications.get_id_by_name(os.environ.get("WML_SOFTWARE_SPEC", "runtime-24.1-py3.11"))
    meta = {
        client.repository.ModelMetaNames.NAME: name,
        client.repository.ModelMetaNames.DESCRIPTION: description,
        client.repository.ModelMetaNames.TYPE: os.environ.get("WML_MODEL_TYPE", "scikit-learn_1.3"),
        client.repository.ModelMetaNames.SOFTWARE_SPEC_UID: sw_id,
    }
    details = client.repository.store_model(model=pipeline, meta_props=meta, training_data=X, training_target=y)
    return client.repository.get_model_id(details)


def create_or_update_deployment(client: APIClient, model_id: str, name: str) -> str:
    """Create an ONLINE deployment, or point the existing one at the new model version."""
    existing = find_deployment_id(client, name)
    if existing:
        client.deployments.update(existing, {client.deployments.ConfigurationMetaNames.ASSET: {"id": model_id}})
        return existing
    dep = client.deployments.create(model_id, meta_props={
        client.deployments.ConfigurationMetaNames.NAME: name,
        client.deployments.ConfigurationMetaNames.ONLINE: {},
    })
    return client.deployments.get_id(dep)
