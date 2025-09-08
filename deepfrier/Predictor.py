import os
import csv
import glob
import json
import gzip
import secrets

import numpy as np
import onnxruntime as ort

from .utils import load_catalogue, load_FASTA, load_predicted_PDB, seq2onehot


class Predictor(object):
    """
    Class for loading trained ONNX models and computing GO/EC predictions.
    """
    def __init__(self, model_path: str, gcn: bool = True, threads: int = 0):
        """
        model_path: path to the .onnx model file
        gcn:        whether this is a GCN model (expects contact map + sequence)
        threads:    number of CPU threads for ONNX Runtime
        """
        self.model_path = model_path
        self.gcn = gcn
        self.threads = threads
        self._load_model()
        self._load_metadata()

    def _load_model(self):
        # Configure ONNX Runtime session for CPU execution
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self.threads
        sess_opts.inter_op_num_threads = self.threads
        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"]
        )
        # Cache input and output names
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

    def _load_metadata(self):
        # Load GO term metadata JSON
        base, _ = os.path.splitext(self.model_path)
        params_file = f"{base}_model_params.json"
        with open(params_file, 'r') as jf:
            md = json.load(jf)
        self.gonames = np.asarray(md['gonames'])
        self.goterms = np.asarray(md['goterms'])
        self.thresh = 0.1 * np.ones(len(self.goterms))

    def _load_cmap(self, filename, cmap_thresh=10.0):
        # identical to original for loading contact maps and sequences
        if filename.endswith('.pdb'):
            D, seq = load_predicted_PDB(filename)
            A = np.double(D < cmap_thresh)
        elif filename.endswith('.npz'):
            cmap = np.load(filename)
            if 'C_alpha' not in cmap:
                raise ValueError("C_alpha not in *.npz dict.")
            D = cmap['C_alpha']
            A = np.double(D < cmap_thresh)
            seq = str(cmap['seqres'])
        elif filename.endswith('.pdb.gz'):
            rnd = secrets.token_hex(10) + '.pdb'
            with gzip.open(filename, 'rb') as f, open(rnd, 'w') as out:
                out.write(f.read().decode())
            D, seq = load_predicted_PDB(rnd)
            A = np.double(D < cmap_thresh)
            os.remove(rnd)
        else:
            raise ValueError("File must be *.npz or *.pdb[.gz] format.")
        S = seq2onehot(seq)
        return A, S, seq

    def _run_onnx(self, inputs: dict) -> np.ndarray:
        outputs = self.session.run(self.output_names, inputs)
        out = outputs[0] if len(outputs) == 1 else outputs
        return out

    def predict(self, path: str, cmap_thresh: float = 10.0, chain='query'):
        """
        Predict a single protein from a PDB or npz file.
        """
        A, S, seq = self._load_cmap(path, cmap_thresh)
        # reshape batch dimension
        if self.gcn:
            inp = {
                self.input_names[0]: A.astype(np.float32).reshape(1, *A.shape),
                self.input_names[1]: S.astype(np.float32).reshape(1, *S.shape)
            }
        else:
            inp = {self.input_names[0]: S.astype(np.float32).reshape(1, *S.shape)}
        pred = self._run_onnx(inp)
        y = pred[:, :, 0].reshape(-1) if pred.ndim==3 else pred.reshape(-1)
        # collect terms
        go_idx = np.where(y >= self.thresh)[0]
        results = [(self.goterms[i], self.gonames[i], float(y[i])) for i in go_idx]
        return results

    def predict_from_PDB_dir(self, dir_name: str, cmap_thresh: float = 10.0):
        """
        Compute predictions for all PDB files in a directory.
        """
        pdbs = glob.glob(os.path.join(dir_name, '*.pdb*'))
        chains = [os.path.splitext(os.path.basename(p))[0] for p in pdbs]
        self.chain2path = dict(zip(chains, pdbs))
        self.Y_hat = np.zeros((len(chains), len(self.goterms)), dtype=float)
        self.prot2goterms = {}
        for i, c in enumerate(chains):
            res = self.predict(self.chain2path[c], cmap_thresh, chain=c)
            self.prot2goterms[c] = res
            for term, _, score in res:
                idx = np.where(self.goterms == term)[0][0]
                self.Y_hat[i, idx] = score
        return self.Y_hat

    def predict_from_catalogue(self, catalogue_fn: str, cmap_thresh: float = 10.0):
        """
        Compute predictions from a catalogue mapping chains to files.
        """
        self.chain2path = load_catalogue(catalogue_fn)
        chains = list(self.chain2path.keys())
        self.Y_hat = np.zeros((len(chains), len(self.goterms)), dtype=float)
        self.prot2goterms = {}
        for i, c in enumerate(chains):
            res = self.predict(self.chain2path[c], cmap_thresh, chain=c)
            self.prot2goterms[c] = res
            for term, _, score in res:
                idx = np.where(self.goterms == term)[0][0]
                self.Y_hat[i, idx] = score
        return self.Y_hat

    def predict_from_fasta(self, fasta_fn: str):
        """
        Compute predictions for sequences in a FASTA file (CNN only).
        """
        chains, seqs = load_FASTA(fasta_fn)
        self.Y_hat = np.zeros((len(chains), len(self.goterms)), dtype=float)
        self.prot2goterms = {}
        for i, (c, s) in enumerate(zip(chains, seqs)):
            S = seq2onehot(str(s))
            inp = {self.input_names[0]: S.astype(np.float32).reshape(1, *S.shape)}
            pred = self._run_onnx(inp)
            y = pred.reshape(-1) if pred.ndim==2 else pred[:, :, 0].reshape(-1)
            go_idx = np.where(y >= self.thresh)[0]
            res = [(self.goterms[j], self.gonames[j], float(y[j])) for j in go_idx]
            self.prot2goterms[c] = res
            self.Y_hat[i] = y
        return self.Y_hat

    def export_csv(self, output_fn: str, verbose: bool = False):
        """
        Export predictions to CSV.
        """
        with open(output_fn, 'w', newline='') as csvFile:
            writer = csv.writer(csvFile)
            writer.writerow(['Protein', 'GO_term/EC', 'Score', 'Name'])
            for prot, res in self.prot2goterms.items():
                for term, name, score in sorted(res, key=lambda x: x[2], reverse=True):
                    writer.writerow([prot, term, f"{score:.5f}", name])
        if verbose:
            for prot, res in self.prot2goterms.items():
                for term, name, score in sorted(res, key=lambda x: x[2], reverse=True):
                    print(prot, term, f"{score:.5f}", name)

    def save_predictions(self, output_fn: str):
        """
        Save predictions as JSON.
        """
        out = {
            'chains': list(self.prot2goterms.keys()),
            'goterms': self.goterms.tolist(),
            'gonames': self.gonames.tolist(),
            'Y_hat': self.Y_hat.tolist()
        }
        with open(output_fn, 'w') as fw:
            json.dump(out, fw, indent=1)

    def compute_GradCAM(self, *args, **kwargs):
        raise NotImplementedError("GradCAM is not supported for ONNX models.")

    def save_GradCAM(self, *args, **kwargs):
        raise NotImplementedError("GradCAM is not supported for ONNX models.")
