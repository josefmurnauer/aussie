import matplotlib.pyplot as plt
import numpy as np

from src.utils.effake import particle_level_reference
from src.utils.weights import event_sign, mean_logweight
import os
import torch

from collections import defaultdict
from hydra.utils import instantiate
from matplotlib.backends.backend_pdf import PdfPages

from scipy.special import expit
from src.utils.metrics import weighted_auc

from src.experiments.training import TrainingExperiment
from src.utils.metrics import (
    compute_observable_metrics,
    save_metrics_pdf,
    _flatten_metrics_dict,
)


class ClassificationExperiment(TrainingExperiment):

    @torch.inference_mode()
    def evaluate(self, dataloader, tag=None):
        """
        Evaluates the Classifier on the test dataset.
        Predictions are saved alongside truth labels
        """

        self.model.eval()

        # get predictions across the test set
        predictions = defaultdict(list)

        # collect predictions
        lw_x = [
            self.model(batch.to(self.device, non_blocking=True)).squeeze(-1)
            for batch in dataloader
        ]

        if self.model.ensembled:
            predictions["lw_x"] = torch.cat(lw_x, dim=1).cpu()
        else:
            predictions["lw_x"] = torch.cat(lw_x, dim=0).unsqueeze(0).cpu()

        return predictions

    def plot(self):

        if self.cfg.atlas_style:
            from src.utils import plotting_atlasstyle as plotting
        else:
            from src.utils import plotting
        pcfg = self.cfg.plotting
        pw = pcfg.pagewidth

        savedir = os.path.join(self.exp_dir, "plots")
        os.makedirs(savedir, exist_ok=True)

        # read (untransformed) test data
        self.log.info("Loading test data")
        dset = self.read_dataset()  # TODO: Just use test loader
        _, _, test_set = self.split_dataset(dset)

        # read predicted weights
        self.log.info("Reading predictions from disk")
        record = np.load(os.path.join(self.exp_dir, "predictions_test.npz"))

        labels = test_set[:].labels
        mask_sim = labels == 0
        mask_dat = ~mask_sim
        lw_x = record["lw_x"]
        lw_x_sim = mean_logweight(lw_x[..., mask_sim.numpy()])  # arithmetic mean of R over members

        # signed MC weights (log|w| in sample_logweights, sign in sample_sign)
        sign_sim = event_sign(test_set[:], mask_sim.numpy())
        sign_dat = event_sign(test_set[:], mask_dat.numpy())
        sample_logweights = test_set[:].sample_logweights
        if sample_logweights is not None:
            lw_sample = sample_logweights.numpy()          # [N_test] all events, log|w|
            lw_mc_sample  = lw_sample[mask_sim.numpy()]    # [N_sim]
            lw_dat_sample = lw_sample[mask_dat.numpy()]    # [N_dat]
            sim_weights = sign_sim * np.exp(lw_mc_sample)
            exp_weights = sign_dat * np.exp(lw_dat_sample)
        else:
            lw_mc_sample = 0.0
            exp_weights = None
            sim_weights = None

        # the classifier curve starts from the sim weights ONCE: the previous iteration's lw_z_sim
        # (already holds log|w|; the dataset read here is the raw one) or the MC log-weights
        if (p := self.cfg.prev_it_path) is not None:
            lw_x_sim = lw_x_sim + mean_logweight(np.load(os.path.join(p, "unf/predictions_test.npz"))["lw_z_sim"])
        else:
            lw_x_sim = lw_x_sim + lw_mc_sample

        # ----------------------------------------------------------------
        # Detect whether the "data" population has particle-level truth
        # info. WWbbData (token-based) exposes mask_z; WWbbMultiData
        # (scalar-feature) does not, so fall back to checking whether z
        # itself is non-trivially non-zero for that population. This makes
        # the plotting logic work correctly for BOTH:
        #   - Herwig pseudodata (MC, has truth)
        #   - real collision data (no truth at all)
        # ----------------------------------------------------------------
        z_dat_check = test_set[:].z[mask_dat]
        mask_z_all = test_set[:].mask_z
        if mask_z_all is not None:
            data_has_truth = bool(mask_z_all[mask_dat].any())
        else:
            data_has_truth = bool((z_dat_check != 0).any())

        if not data_has_truth:
            self.log.info(
                "Data population has no particle-level truth information -- "
                "latents.pdf will show only the (unweighted vs. reweighted) "
                "sim truth curve, without a data-truth reference."
            )

        # latents
        self.log.info("Plotting part latents")
        if dset.aux_z is None:
            z_sim = test_set[:].z[mask_sim]
            z_dat = test_set[:].z[mask_dat] if data_has_truth else None
        else:
            z_sim = test_set[:].aux_z[mask_sim]
            z_dat = test_set[:].aux_z[mask_dat] if data_has_truth else None

        # efficiency/fake samples: particle-level reference = reconstructed fiducial data events,
        # acceptance weight divided out (src/utils/effake.py); unchanged otherwise
        z_dat_t, exp_weights_t = particle_level_reference(
            test_set[:].event_flags, test_set[:].acceptance, mask_sim, mask_dat, z_dat, exp_weights, self.log)

        with PdfPages(os.path.join(savedir, "latents.pdf")) as pdf:
            for obs in self.process.observables_z:

                if data_has_truth:
                    # --- linear bins: sim vs data truth, both curves ---
                    fig, ax = plotting.plot_reweighting(
                        exp=obs.compute(z_dat_t).numpy(),
                        sim=obs.compute(z_sim).numpy(),
                        weights_list=[np.exp(lw_x_sim)],
                        variance_list=[None],
                        names_list=["Classifier"],
                        xlabel=obs.label,
                        figsize=np.array([1, 7 / 8]) * pw / 2,
                        num_bins=pcfg.num_bins,
                        discrete=obs.discrete,
                        log_bins=obs.log_bins,
                        logy=obs.logy,
                        qlims=obs.qlims,
                        xlims=obs.xlims,
                        name_exp="Herwig Pseudo-Data",
                        exp_weights=exp_weights_t,
                        sim_weights=sim_weights,
                    )
                    pdf.savefig(fig)
                    plt.close(fig)

                    # --- log bins (only for observables explicitly marked
                    # as suitable for it) ---
                    if obs.log_bins:
                        fig, ax = plotting.plot_reweighting(
                            exp=obs.compute(z_dat_t).numpy(),
                            sim=obs.compute(z_sim).numpy(),
                            weights_list=[np.exp(lw_x_sim)],
                            variance_list=[None],
                            names_list=["Classifier"],
                            xlabel=obs.label,
                            figsize=np.array([1, 7 / 8]) * pw / 2,
                            num_bins=pcfg.num_bins,
                            discrete=False,
                            log_bins=True,
                            logx=True,
                            logy=obs.logy,
                            qlims=obs.qlims,
                            xlims=None,
                            name_exp="Herwig Pseudo-Data",
                            exp_weights=exp_weights_t,
                            sim_weights=sim_weights,
                        )
                        pdf.savefig(fig)
                        plt.close(fig)

                else:
                    # --- no data truth available: plot sim-only, showing
                    # the unweighted vs. classifier-reweighted truth
                    # curves. exp and sim are both set to the sim array,
                    # with show_sim=False so the raw "Sim" curve isn't
                    # duplicated -- the "data"-slot curve becomes exactly
                    # the unweighted sim baseline (relabeled), and
                    # add_chi2=False since sim-vs-itself is meaningless.
                    sim_vals = obs.compute(z_sim).numpy()

                    fig, ax = plotting.plot_reweighting(
                        exp=sim_vals,
                        sim=sim_vals,
                        log_bins=obs.log_bins,
                        xlims=obs.xlims,
                        exp_weights=None,
                        name_exp="Sim (unweighted)",
                        weights_list=[np.exp(lw_x_sim)],
                        variance_list=[None],
                        names_list=["Classifier"],
                        xlabel=obs.label,
                        figsize=np.array([1, 7 / 8]) * pw / 2,
                        num_bins=pcfg.num_bins,
                        discrete=obs.discrete,
                        logy=obs.logy,
                        qlims=obs.qlims,
                        sim_weights=sim_weights,
                        show_sim=False,
                        add_chi2=False,
                    )
                    pdf.savefig(fig)
                    plt.close(fig)

                    if obs.log_bins:
                        fig, ax = plotting.plot_reweighting(
                            exp=sim_vals,
                            sim=sim_vals,
                            log_bins=True,
                            logx=True,
                            xlims=None,
                            exp_weights=None,
                            name_exp="Sim (unweighted)",
                            weights_list=[np.exp(lw_x_sim)],
                            variance_list=[None],
                            names_list=["Classifier"],
                            xlabel=obs.label,
                            figsize=np.array([1, 7 / 8]) * pw / 2,
                            num_bins=pcfg.num_bins,
                            discrete=obs.discrete,
                            logy=obs.logy,
                            qlims=obs.qlims,
                            sim_weights=sim_weights,
                            show_sim=False,
                            add_chi2=False,
                        )
                        pdf.savefig(fig)
                        plt.close(fig)

        # observables
        self.log.info("Plotting reco observables")
        if dset.aux_x is None:
            x_dat = test_set[:].x[mask_dat]
            x_sim = test_set[:].x[mask_sim]
        else:
            x_dat = test_set[:].aux_x[mask_dat]
            x_sim = test_set[:].aux_x[mask_sim]
        with PdfPages(os.path.join(savedir, "observables.pdf")) as pdf:
            for obs in self.process.observables_x:
                # --- linear bins ---
                fig, ax = plotting.plot_reweighting(
                    exp=obs.compute(x_dat).numpy(),
                    sim=obs.compute(x_sim).numpy(),
                    weights_list=[np.exp(lw_x_sim)],
                    variance_list=[None],
                    names_list=["Classifier"],
                    xlabel=obs.label,
                    figsize=np.array([1, 7 / 8]) * pw / 2,
                    num_bins=pcfg.num_bins,
                    discrete=obs.discrete,
                    log_bins=obs.log_bins,
                    logy=obs.logy,
                    qlims=obs.qlims,
                    xlims=obs.xlims,
                    name_exp="Herwig Pseudo-Data",
                    exp_weights=exp_weights,
                    sim_weights=sim_weights,
                )
                pdf.savefig(fig)
                plt.close(fig)

                # --- log bins (only for observables explicitly marked as
                # suitable for it) ---
                if obs.log_bins:
                    fig, ax = plotting.plot_reweighting(
                        exp=obs.compute(x_dat).numpy(),
                        sim=obs.compute(x_sim).numpy(),
                        weights_list=[np.exp(lw_x_sim)],
                        variance_list=[None],
                        names_list=["Classifier"],
                        xlabel=obs.label,
                        figsize=np.array([1, 7 / 8]) * pw / 2,
                        num_bins=pcfg.num_bins,
                        discrete=False,
                        log_bins=True,
                        logx=True,
                        logy=obs.logy,
                        qlims=obs.qlims,
                        xlims=None,
                        name_exp="Herwig Pseudo-Data",
                        exp_weights=exp_weights,
                        sim_weights=sim_weights,
                    )
                    pdf.savefig(fig)
                    plt.close(fig)

            labels = labels.int().numpy()
            wx = sign_sim * np.exp(lw_x_sim)
            lw_x = mean_logweight(lw_x)
            preds = expit(lw_x)
            sample_weights = np.ones(len(labels))
            # sample_weights[labels == 0] = wx # this would give the calibration AUC
            if exp_weights is not None:  # both classes with their (signed) MC weights
                sample_weights[labels == 1] = exp_weights
                sample_weights[labels == 0] = sim_weights

            fig, ax = plotting.plot_reweighting(
                # fig, ax = plotting.plot_reweighting_ensemble(
                exp=lw_x[mask_dat],
                sim=lw_x[mask_sim],
                weights_list=[wx],
                variance_list=[None],
                names_list=["Classifier"],
                figsize=np.array([1, 7 / 8]) * pw / 2,
                num_bins=pcfg.num_bins,
                discrete=False,  # score axis (not the last observable of the loop)
                name_exp="Herwig Pseudo-Data",
                exp_weights=exp_weights,
                sim_weights=sim_weights,
                xlabel=r"$\log R_\theta(x)$",
                logy=True,
                qlims=(1e-5, 1 - 1e-5),
                density=False,  # absolute yields: chi2 and pulls never normalised
                ratio_lims=(0.6, 1.4),
            )

            plt.subplots_adjust(top=0.9)
            auc = weighted_auc(labels, preds, sample_weights)  # signed weights allowed
            fig.suptitle(f"AUC = {auc:.5f}")

            pdf.savefig(fig)
            plt.close(fig)

        # ----------------------------------------------------------------
        # Evaluation metrics summary (chi2, Wasserstein, MSE per observable)
        # ----------------------------------------------------------------
        self.log.info("Computing evaluation metrics")
        weights_list_metrics = [np.exp(lw_x_sim)] if lw_x_sim is not None else []
        names_list_metrics = ["Classifier"] if lw_x_sim is not None else []

        obs_names_x, metrics_x = compute_observable_metrics(
            self.process.observables_x,
            x_dat, x_sim,
            exp_weights, sim_weights,
            weights_list_metrics, names_list_metrics,
            num_bins=pcfg.num_bins,
            name_sim="MC Simulation Pythia",
        )

        metrics_to_save = {"observables_x": {"names": obs_names_x, **metrics_x}}

        with PdfPages(os.path.join(savedir, "metrics.pdf")) as pdf:
            save_metrics_pdf(pdf, obs_names_x, metrics_x, prefix="Reco-level: ")

            if data_has_truth:
                obs_names_z, metrics_z = compute_observable_metrics(
                    self.process.observables_z,
                    z_dat_t, z_sim,
                    exp_weights_t, sim_weights,
                    weights_list_metrics, names_list_metrics,
                    num_bins=pcfg.num_bins,
                    name_sim="MC Simulation Pythia",
                )
                save_metrics_pdf(pdf, obs_names_z, metrics_z, prefix="Truth-level: ")
                metrics_to_save["observables_z"] = {"names": obs_names_z, **metrics_z}

        # save raw metric values (not just the PDF) so downstream tools
        # (e.g. benchmark comparison scripts, IterationExperiment summary)
        # can aggregate across many runs without re-running inference
        np.savez(
            os.path.join(savedir, "metrics.npz"),
            **_flatten_metrics_dict(metrics_to_save),
        )