import pubchempy as pcp
from rdkit import Chem
from rdkit.Chem import Draw
import pandas as pd
from rdkit.Chem.rdFMCS import FindMCS
from rdkit.Chem import Draw, AllChem
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform

def get_smiles(name):
    try:
        hits = pcp.get_compounds(name, "name")
        if len(hits) == 0:
            return {
                "query_name": name,
                "cid": None,
                "iupac_name": None,
                "canonical_smiles": None,
                "isomeric_smiles": None,
                "status": "not found"
            }

        c = hits[0]
        return {
            "query_name": name,
            "cid": c.cid,
            "iupac_name": c.iupac_name,
            "canonical_smiles": c.canonical_smiles,
            "isomeric_smiles": c.isomeric_smiles,
            "status": "found"
        }

    except Exception as e:
        return {
            "query_name": name,
            "cid": None,
            "iupac_name": None,
            "canonical_smiles": None,
            "isomeric_smiles": None,
            "status": f"error: {e}"
        }

def findCommonCore(comps, **kwargs):
    if(len(comps) < 2):
        return comps
        
    mcs = FindMCS(comps, **kwargs)
    
    if mcs.numAtoms == 0:
        print("No common core found")
        return comps
        
    core = Chem.MolFromSmarts(mcs.smartsString)
    
    # Generate 2D coordinates for the core template
    AllChem.Compute2DCoords(core)
    
    # Align both molecules to the core
    [AllChem.GenerateDepictionMatching2DStructure(d, core) for d in comps]
    return comps

def GetSimMatrix(df, mol_col):
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius = 2, fpSize = 1024)
    df["FP"] = df[mol_col].apply(lambda mol: fpgen.GetFingerprint(mol))
    sim_table = []
    for i in df["FP"].tolist():
        sim_table.append(DataStructs.BulkTanimotoSimilarity(i, df["FP"].tolist()))
    sim_table = pd.DataFrame(sim_table, index=df.index.tolist(), columns=df.index.tolist())
    return sim_table


def GetClusters(sim_table, method = "ward", criterion="distance", threshold = 0.65):
    dist = 1-sim_table
    dist = squareform(dist, checks=False)
    lm = linkage(dist, method = method)
    fcs = fcluster(lm, t = threshold, criterion=criterion)
    return fcs

def calc_basic_descriptors(mol):
    return pd.Series({
        "MW": Descriptors.MolWt(mol),
        "cLogP": Crippen.MolLogP(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "HBD": rdMolDescriptors.CalcNumHBD(mol),
        "HBA": rdMolDescriptors.CalcNumHBA(mol),
        "RotB": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "AromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "HeavyAtoms": mol.GetNumHeavyAtoms(),
        "FormalCharge": Chem.GetFormalCharge(mol),
    })