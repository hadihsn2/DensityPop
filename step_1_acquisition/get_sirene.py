"""
get_sirene.py

Downloads SIRENE dataset using API
"""

import requests
import yaml
import json
from pathlib import Path


def load_api_key():
    """Returns the API key in yaml"""
    with open("step_1_acquisition/api_keys.yaml", 'r') as file:
        data = yaml.safe_load(file)
    return data["API"]["sirene"]["api_key"]

#URL = data["API"]["sirene"]["url"]

#REQUEST = f"curl --location 'https://api.insee.fr/api-sirene/3.11' --header 'X-INSEE-Api-Key-Integration: {API_KEY}'"


def search_entreprise_by_siren(siren, api_key):
    """
    Recherche une entreprise par son numéro SIREN
    
    Args:
        siren (str): Numéro SIREN (9 chiffres)
        api_key (str): Clé API INSEE
        
    Returns:
        dict: Données de l'entreprise
    """
    url = f"https://api.insee.fr/entreprises/sirene/V3.11/siren/{siren}"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json"
    }
    
    response = requests.get(url, headers=headers)
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Erreur {response.status_code}: {response.text}")
        return None
 
 
def search_entreprise_by_siret(siret, api_key):
    """
    Recherche un établissement par son numéro SIRET
    
    Args:
        siret (str): Numéro SIRET (14 chiffres)
        api_key (str): Clé API INSEE
        
    Returns:
        dict: Données de l'établissement
    """
    url = f"https://api.insee.fr/entreprises/sirene/V3.11/siret/{siret}"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json"
    }
    
    response = requests.get(url, headers=headers)
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Erreur {response.status_code}: {response.text}")
        return None
 
 
def search_entreprises(query, api_key, nombre=20):
    """
    Recherche des entreprises selon des critères
    
    Args:
        query (str): Requête de recherche (ex: "denominationUniteLegale:GOOGLE")
        api_key (str): Clé API INSEE
        nombre (int): Nombre de résultats souhaités
        
    Returns:
        dict: Liste des entreprises trouvées
    """
    url = "https://api.insee.fr/entreprises/sirene/V3.11/siren"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json"
    }
    
    params = {
        "q": query,
        "nombre": nombre
    }
    
    response = requests.get(url, headers=headers, params=params)
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Erreur {response.status_code}: {response.text}")
        return None
 
 
def search_etablissements(query, api_key, nombre=20):
    """
    Recherche des établissements selon des critères
    
    Args:
        query (str): Requête de recherche
        api_key (str): Clé API INSEE
        nombre (int): Nombre de résultats souhaités
        
    Returns:
        dict: Liste des établissements trouvés
    """
    url = "https://api.insee.fr/entreprises/sirene/V3.11/siret"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json"
    }
    
    params = {
        "q": query,
        "nombre": nombre
    }
    
    response = requests.get(url, headers=headers, params=params)
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Erreur {response.status_code}: {response.text}")
        return None
 
 
def main():
    """Exemple d'utilisation"""
    # Charger la clé API
    api_key = load_api_key()
    
    print("=== Exemples d'utilisation de l'API SIRENE ===\n")
    
    # Exemple 1: Recherche par SIREN
    print("1. Recherche par SIREN (ex: 552 032 534 - Google France)")
    siren_data = search_entreprise_by_siren("552032534", api_key)
    if siren_data:
        print(json.dumps(siren_data, indent=2, ensure_ascii=False))
    
    print("\n" + "="*50 + "\n")
    
    # Exemple 2: Recherche par SIRET
    print("2. Recherche par SIRET")
    siret_data = search_entreprise_by_siret("55203253400047", api_key)
    if siret_data:
        print(json.dumps(siret_data, indent=2, ensure_ascii=False))
    
    print("\n" + "="*50 + "\n")
    
    # Exemple 3: Recherche par nom d'entreprise
    print("3. Recherche par dénomination")
    search_results = search_entreprises(
        "denominationUniteLegale:AIRBUS",
        api_key,
        nombre=5
    )
    if search_results:
        print(f"Nombre de résultats: {search_results.get('header', {}).get('total', 0)}")
        for entreprise in search_results.get('unitesLegales', [])[:3]:
            print(f"  - {entreprise.get('periodesUniteLegale', [{}])[0].get('denominationUniteLegale', 'N/A')}")
            print(f"    SIREN: {entreprise.get('siren', 'N/A')}")
    
    print("\n" + "="*50 + "\n")
    
    # Exemple 4: Recherche par code postal
    print("4. Recherche d'établissements par code postal (ex: 75001 Paris)")
    etablissements = search_etablissements(
        "codePostalEtablissement:75001",
        api_key,
        nombre=10
    )
    if etablissements:
        print(f"Nombre de résultats: {etablissements.get('header', {}).get('total', 0)}")
        for etab in etablissements.get('etablissements', [])[:5]:
            periode = etab.get('periodesEtablissement', [{}])[0]
            unite = etab.get('uniteLegale', {})
            print(f"  - {periode.get('enseigne1Etablissement') or unite.get('denominationUniteLegale', 'N/A')}")
            print(f"    SIRET: {etab.get('siret', 'N/A')}")
 
 
if __name__ == "__main__":
    main()