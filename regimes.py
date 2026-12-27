# --!                                        --!
# --! nominal regime and excursion transient --!
# --!                                        --!

from abc import abstractmethod
from abc import ABC as interface
from collections import namedtuple

import numpy as np
import argparse
import torch

import util_data
import util_nn


regimes = namedtuple('regimes', 'nominal excursion')


class encoder_dataset_with_labels(torch.utils.data.Dataset):

    def __init__(self, timeseries, labels, past_nsample=48, future_nsample=24):

        self.past_nsample = past_nsample
        self.future_nsample = future_nsample

        self.data = torch.as_tensor(timeseries)
        self.labels = torch.as_tensor(labels)
        self.index = []

        ntraj = self.data.shape[0]
        nsample = self.data.shape[1]

        for traj_id in range(ntraj):
            for center in range(past_nsample, nsample - future_nsample):
                self.index.append(
                    (traj_id, center, self.labels[traj_id, center]))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):

        traj_id, center, label = self.index[idx]

        x = self.data[traj_id]

        past = x[center - self.past_nsample:center]
        future = x[center:center + self.future_nsample]

        return (
            past, future,
            traj_id, center, label)


class encoder_dataset_no_labels(torch.utils.data.Dataset):

    def __init__(self, timeseries, past_nsample=48, future_nsample=24):

        self.past_nsample = past_nsample
        self.future_nsample = future_nsample

        self.data = torch.as_tensor(timeseries)
        self.index = []

        ntraj = self.data.shape[0]
        nsample = self.data.shape[1]

        for traj_id in range(ntraj):
            for center in range(past_nsample, nsample - future_nsample):
                self.index.append((traj_id, center))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):

        traj_id, center = self.index[idx]
        x = self.data[traj_id]

        past = x[center-self.past_nsample:center]
        future = x[center:center+self.future_nsample]

        return (
            past, future,
            traj_id, center)


class encoder(torch.nn.Module):
    """ Encodes future-consistent latent representation for subsequent regime classification. """

    def __init__(self, window_nsample, window_ndim, latent_ndim):
        super().__init__()

        self.net = torch.nn.Sequential(
            torch.nn.Linear(window_nsample * window_ndim, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, latent_ndim)
        )

    def forward(self, x):
        return self.net(x)


class classifier_dataset_with_labels(torch.utils.data.Dataset):

    def __init__(self, signatures, labels, window_nsample=16):

        self.data = torch.as_tensor(signatures, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.window_nsample = window_nsample

        self.index = []
        ntraj = self.data.shape[0]
        nsample = self.data.shape[1]

        for traj_id in range(ntraj):
            for center in range(window_nsample, nsample - window_nsample):
                self.index.append(
                    (traj_id, center, self.labels[traj_id, center]))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):

        traj_id, center, label = self.index[idx]
        window = self.data[traj_id, center-self.window_nsample:center+self.window_nsample]

        return (window, label)


class classifier_dataset_with_labels_and_negation(torch.utils.data.Dataset):

    def __init__(self, signatures, labels, window_nsample=16):

        self.data = torch.as_tensor(signatures, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.window_nsample = window_nsample

        self.index = []
        ntraj = self.data.shape[0]
        nsample = self.data.shape[1]

        for traj_id in range(ntraj):
            for center in range(window_nsample, nsample - window_nsample):

                negated = False
                self.index.append(
                    (traj_id, center, self.labels[traj_id, center], negated))

                negated = True
                self.index.append(
                    (traj_id, center, self.labels[traj_id, center], negated))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):

        traj_id, center, label, negated = self.index[idx]
        sign_factor = -1.0 if negated else 1.0
        window = sign_factor * self.data[traj_id, center-self.window_nsample:center+self.window_nsample]

        return (window, label)


class classifier_dataset_no_labels(torch.utils.data.Dataset):

    def __init__(self, signatures, window_nsample=16):

        self.data = torch.as_tensor(signatures, dtype=torch.float32)
        self.window_nsample = window_nsample

        self.index = []
        ntraj = self.data.shape[0]
        nsample = self.data.shape[1]

        for traj_id in range(ntraj):
            for center in range(window_nsample, nsample - window_nsample):
                self.index.append((traj_id, center))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):

        traj_id, center = self.index[idx]
        window = self.data[traj_id, center-self.window_nsample:center+self.window_nsample]

        return window
        

class classifier(torch.nn.Module):
    """ Classifies latent dynamical signatures to identify nominal and excursion regimes. """

    def __init__(self, input_ndim=3):
        super().__init__()

        self.features = torch.nn.Sequential(
            torch.nn.Conv1d(
                in_channels=input_ndim,
                out_channels=16,
                kernel_size=5,
                padding=2
            ),
            torch.nn.ReLU(),

            torch.nn.Conv1d(
                in_channels=16,
                out_channels=32,
                kernel_size=5,
                padding=2
            ),
            torch.nn.ReLU(),
        )

        self.classifier = torch.nn.Linear(32, 2)

    def forward(self, x):

        x = self.features(x)
        x = torch.mean(x, dim=-1)
        return self.classifier(x)


def compute_loss_variance(z):
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    return torch.mean(torch.relu(1.0 - std))


def compute_loss_slow(z, traj_id, center, temp_lag=1):
    loss = 0.0
    count = 0

    for traj in torch.unique(traj_id):

        idx = (traj_id == traj)
        z_traj = z[idx]
        c_traj = center[idx]

        order = torch.argsort(c_traj)
        z_traj = z_traj[order]
        dz = z_traj[temp_lag:] - z_traj[:-temp_lag]

        loss += (dz**2).mean()
        count += 1

    return loss / max(count,1)


def train_encoder(model_past, model_future, dataloader, temp_lag=1, alpha=1e-1, beta=1e-2, nepoch=100, lr=1e-3):
    """Trains past and future encoder models in parallel."""

    optimizer = torch.optim.Adam(list(model_past.parameters()) + list(model_future.parameters()), lr=lr)
    mse_loss = torch.nn.MSELoss()

    print(f'[note]: training encoder models for {nepoch} epochs with {lr} learning rate')

    for epoch in range(nepoch):
        total_loss = 0.0

        # --! encoder training is unsupervised, i.e. there is no need for labels.
        # --! yet certain systems have labels, and thus the data loader can
        # --! return labels in the fifth element of the tuple. to account
        # --! for the rest of the systems that do not have labels, it
        # --! is important to explicitly ignore any element that
        # --! comes after the first four.
        for past, future, traj_id, center, *_ in dataloader:

            z = model_past(torch.flatten(past, start_dim=1))
            h = model_future(torch.flatten(future, start_dim=1))

            loss_future = mse_loss(z, h)
            loss_var_z = compute_loss_variance(z)
            loss_var_h = compute_loss_variance(h)

            loss_slow = compute_loss_slow(z[:, -1], traj_id, center, temp_lag=temp_lag)

            loss = (
                loss_future
                + beta * loss_var_z + beta * loss_var_h
                + alpha * loss_slow
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if epoch % 20 == 0:
            print(f"\tepoch {epoch}, loss: {total_loss / len(dataloader):.6f}")

    print("")


def train_classifier(model, dataloader, nepoch=100, lr=1e-3):

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    print(f'[note]: training classifier model for {nepoch} epochs with {lr} learning rate')

    for epoch in range(nepoch):
        total_loss = 0.0

        for x, y in dataloader:
            x = torch.transpose(x, -1, -2)

            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if epoch % 20 == 0:
            print(f"\tepoch {epoch}, loss: {total_loss / len(dataloader):.6f}")

    print("")


class dataset_builder(interface):
    """Builds a dataset following the Builder design pattern."""

    @abstractmethod
    def add_labels(self, labels):
        pass

    @abstractmethod
    def set_negation(self, negated):
        pass

    @abstractmethod
    def build(self, data, past_nsample=48, future_nsample=24):
        pass


class encoder_dataset_builder(dataset_builder):
    """Builds an encoder dataset."""

    def __init__(self):
        self.labels = None

    def add_labels(self, labels):
        self.labels = labels
        return self

    def set_negation(self, negated):
        raise NotImplementedError()

    def build(self, data, past_nsample=48, future_nsample=24):
        if self.labels is not None:
            return encoder_dataset_with_labels(data, self.labels, past_nsample, future_nsample)
        else:
            return encoder_dataset_no_labels(data, past_nsample, future_nsample)


class classifier_dataset_builder(dataset_builder):
    """Builds a classifier dataset."""

    def __init__(self):
        self.labels = None
        self.negated = False

    def add_labels(self, labels):
        self.labels = labels
        return self

    def set_negation(self, negated):
        self.negated = negated
        return self

    def build(self, data, past_nsample=48, future_nsample=24):
        if self.labels is not None:
            if self.negated:
                return classifier_dataset_with_labels_and_negation(data, self.labels, past_nsample)
            else:
                return classifier_dataset_with_labels(data, self.labels, past_nsample)
        else:
            return classifier_dataset_no_labels(data, past_nsample)


def make_signatures(z, y=None, window_nsample=16):
    """
    Makes latent dynamical signatures out of future-consistent latent representation ``z`` and aligns result with labels ``y``.
    The alignment is defined by half-window length ``window_nsample``.
    """

    nsample = len(z)
    sigs = []
    labels = []

    for center in range(window_nsample, nsample - window_nsample):
        window = z[center-window_nsample:center+window_nsample]
        cov = np.cov(window.T)
        eigvals = np.linalg.eigvalsh(cov)

        sigs.append(eigvals)
        if y is not None: labels.append(y[center])

    return np.stack(sigs), np.stack(labels) if y is not None else None


def make_args_parser():
    parser = argparse.ArgumentParser(description='regimes: identifying dynamical regimes from data')

    # --! time series
    parser.add_argument('--window_ndim', type=int, required=True, help='number of dimensions in time series')
    parser.add_argument('--nwindow', type=int, required=False, default=1024, help='number of windows in time series')
    parser.add_argument('--past_nsample', type=int, required=True, help='number of samples in past window')
    parser.add_argument('--future_nsample', type=int, required=False, default=32, help='number of samples in future window')

    # --! learning representation
    parser.add_argument('--embed_ndim', type=int, required=True, help='number of dimensions in latent representation')
    parser.add_argument('--cov_nsample', type=int, required=True, help='number of samples in covariance half-window w')
    parser.add_argument('--cls_nsample', type=int, required=True, help='number of samples in classification half-window r')

    # --! training
    parser.add_argument('--batch_size', type=int, required=False, default=256, help='training batch size')
    parser.add_argument('--learning_rate', type=float, required=False, default=0.001, help='learning rate during training')
    parser.add_argument('--nepoch', type=int, required=False, default=100, help='number of training epochs')
    parser.add_argument('--temp_lag', type=int, required=False, default=5, help='temporal lag tau of slow coordinate s')
    parser.add_argument('--alpha', type=float, required=False, default=0.1, help='hyperparameter for slow loss')
    parser.add_argument('--beta', type=float, required=False, default=0.01, help='hyperparameter for variance loss')

    return parser


model_output = namedtuple('model_output', ['embed', 'sig', 'score'])


class model(torch.nn.Module):

    def __init__(self, past_nsample, cov_nsample, cls_nsample, window_ndim, embed_ndim):
        super().__init__()

        self.encoder = encoder(past_nsample, window_ndim, embed_ndim)
        self.classifier = classifier(embed_ndim)

        self.past_nsample = past_nsample
        self.cov_nsample = cov_nsample
        self.cls_nsample = cls_nsample

        # --! standard normalization constants of signatures
        #
        # --! we register constants as buffers so that they are saved with model state
        self.register_buffer('sig_mean', torch.zeros(embed_ndim, dtype=torch.float32))
        self.register_buffer('sig_std', torch.ones(embed_ndim, dtype=torch.float32))

        # --! standard normalization constants of input data
        #
        # --! we register constants as buffers so that they are saved with model state
        self.register_buffer('in_mean', torch.zeros(window_ndim, dtype=torch.float32))
        self.register_buffer('in_std', torch.ones(window_ndim, dtype=torch.float32))

    def forward(self, past):
        """
        Runs model's forward pass.

        Required parameters:
            past    3d torch tensor with ``past`` windows of a trajectory shaped as [npast, past_nsample, nchan]

        Returns:
            score   2d torch tensor with classifier scores shaped as [nscore, 2]
        """

        # --! normalize input data
        past = (past - self.in_mean) / self.in_std

        # --! encode past window into latent representation
        z = self.encoder(torch.flatten(past, start_dim=-2))

        # --! convert latent representation into normalized signatures
        sig = self.make_windows(
            z,
            window_nsample=self.cov_nsample,
            window_fun=lambda w: torch.linalg.eigvalsh(torch.cov(w.T)))

        # --! normalize signatures
        sig = (sig - self.sig_mean) / self.sig_std

        # --! classify signatures based on their dynamical behavior
        score = self.classifier(
            torch.transpose(
                self.make_windows(sig, window_nsample=self.cls_nsample), -1, -2))

        return model_output(embed=z, sig=sig, score=score)

    def make_windows(self, traj, window_nsample=16, window_fun=lambda w: w):
        windows = []
        nsample = traj.shape[0]

        for center in range(window_nsample, nsample - window_nsample):
            window = traj[center-window_nsample:center+window_nsample]
            windows.append(window_fun(window))

        return torch.stack(windows)

    def make_inputs(self, trajectories):
        """
        Makes model inputs from given ``trajectories``.
        The ``trajectories`` are split into past windows of size past_nsample in a sliding window fashion.

        Required parameters:
            trajectories    3d torch tensor with shape [ntraj, traj_nsample, nchan]

        Returns:
            inputs          4d torch tensor with shape [ntraj, npast, past_nsample, nchan]
        """
        return trajectories.unfold(1, self.past_nsample, 1).transpose(-1, -2)

    def align_labels(self, labels):
        """
        Aligns ``labels`` with classifier scores.
        The number of ``labels`` is expected to match the number of trajectory samples.
        The number of aligned labels will match the number of rows in the scores.
        This method omits future window length when calculating the position of the last labeled sample in the trajectories.

        Required parameters:
            labels          2d torch tensor shaped as [ntraj, traj_nsample]

        Returns:
            aligned_labels  2d torch tensor shared as [ntraj, nscore]
        """

        w, r = self.cov_nsample, self.cls_nsample
        first = self.past_nsample + w + r
        last = labels.shape[1] - w - r + 1

        return labels[:, first:last]


class training:

    def __init__(self, model, args):
        self.model = model

        # --! create internal states that denote training stages
        self.stage_encode = encoder_training(self, args)
        self.stage_normalize = normalization_training(self, args)
        self.stage_classify = classifier_training(self, args)

        # --! we start with encoder training
        self.stage = self.stage_encode

    def fit_next(self):
        return self.get_stage().next()

    def fit(self, dataset):
        self.get_stage().initialize()
        self.get_stage().run(dataset)

    def get_stage_encode(self):
        return self.stage_encode

    def get_stage_normalize(self):
        return self.stage_normalize

    def get_stage_classify(self):
        return self.stage_classify

    def get_stage(self):
        return self.stage

    def set_stage(self, stage):
        self.stage = stage


class training_stage(interface):

    def __init__(self, training):
        super().__init__()

        # --! reference to training procedure
        self.training = training

    @abstractmethod
    def initialize(self):
        """
        Initializes training stage, e.g., by freezing parts of trained model."""
        return

    @abstractmethod
    def next(self) -> bool:
        """
        Transitions to next state, or immediately returns False if there is no next state."""
        return

    @abstractmethod
    def run(self, dataset):
        return


class encoder_training(training_stage):

    def __init__(self, training, args):
        super().__init__(training)

        self.future_encoder = encoder(args.future_nsample, args.window_ndim, args.embed_ndim)

        self.learning_rate = args.learning_rate
        self.temp_lag = args.temp_lag
        self.nepoch = args.nepoch
        self.alpha = args.alpha
        self.beta = args.beta

    def initialize(self):
        model = self.training.model

        util_nn.unfreeze_module(model.encoder)
        util_nn.freeze_module(model.classifier)

    def next(self):
        self.training.set_stage(self.training.get_stage_normalize())
        return True

    def run(self, dataset):

        print(f'[note]: training encoder model, epochs={self.nepoch}, learning rate={self.learning_rate}')

        model_past = self.training.model
        model_future = self.future_encoder

        in_mean = model_past.in_mean
        in_std = model_past.in_std

        dataloader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False)
        optimizer = torch.optim.Adam(list(model_past.parameters()) + list(model_future.parameters()), lr=self.learning_rate)
        criterion = torch.nn.MSELoss()

        for epoch in range(self.nepoch):
            total_loss = 0.0

            # --! encoder training is unsupervised, i.e. there is no need for labels.
            # --! yet certain systems have labels, and thus the data loader can
            # --! return labels in the fifth element of the tuple. to account
            # --! for the rest of the systems that do not have labels, it
            # --! is important to explicitly ignore any element that
            # --! comes after the first four.
            for past, future, traj_id, center, *_ in dataloader:

                # --! past data is normalized inside model's forward
                out = model_past(past)
                z = out.embed

                # --! we normalize future data manually here
                future = (future - in_mean) / in_std
                h = model_future(torch.flatten(future, start_dim=1))

                loss_future = criterion(z, h)
                loss_var_z = self.compute_loss_variance(z)
                loss_var_h = self.compute_loss_variance(h)

                loss_slow = self.compute_loss_slow(z[:, -1], traj_id, center, temp_lag=self.temp_lag)

                loss = (
                    loss_future
                    + self.beta * loss_var_z + self.beta * loss_var_h
                    + self.alpha * loss_slow
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            if epoch % 20 == 0:
                print(f"\tepoch {epoch}, loss: {total_loss / len(dataloader):.6f}")

        print("")

    def compute_loss_slow(self, z, traj_id, center, temp_lag=1):
        loss = 0.0
        count = 0

        for traj in torch.unique(traj_id):

            idx = (traj_id == traj)
            z_traj = z[idx]
            c_traj = center[idx]

            order = torch.argsort(c_traj)
            z_traj = z_traj[order]
            dz = z_traj[temp_lag:] - z_traj[:-temp_lag]

            loss += (dz**2).mean()
            count += 1

        return loss / max(count,1)


    def compute_loss_variance(self, z):
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        return torch.mean(torch.relu(1.0 - std))


class normalization_training(training_stage):

    def __init__(self, training, args):
        super().__init__(training)

        self.nwindow = args.nwindow
        self.sig_std_min = torch.tensor(1e-3, dtype=torch.float32)

    def initialize(self):
        model = self.training.model

        util_nn.freeze_module(model.encoder)
        util_nn.freeze_module(model.classifier)

        model.encoder.eval()

    def next(self):
        self.training.set_stage(self.training.get_stage_classify())
        return True

    def run(self, dataset):

        print(f'[note]: acquiring normalization constants of signatures')

        model = self.training.model

        # --! extract all past windows from given dataset
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        past, *_ = next(iter(dataloader))

        # --! split past windows according to trajectories
        past = torch.stack(torch.split(past, self.nwindow, dim=0))

        # --! convert past trajectory windows into signatures
        sig = torch.stack([model(p).sig for p in past], dim=0)

        # --! get per-channel normalization constants
        sig_mean = [d.mean() for d in torch.split(sig, 1, dim=-1)]
        sig_std = [torch.maximum(d.std(), self.sig_std_min) for d in torch.split(sig, 1, dim=-1)]

        # --! print measured constants
        sig_mean_print = [d.item() for d in sig_mean]
        sig_std_print = [d.item() for d in sig_std]
        print(f'\tmean:\t{", ".join(
            f"{v:.4f}" for v in sig_mean_print)}\n\tstd:\t{", ".join(
            f"{v:.4f}" for v in sig_std_print)}\n')

        # --! save normalization constants
        model.sig_mean = torch.as_tensor(sig_mean, dtype=torch.float32)
        model.sig_std = torch.as_tensor(sig_std, dtype=torch.float32)


class classifier_training(training_stage):

    def __init__(self, training, args):
        super().__init__(training)

        self.learning_rate = args.learning_rate
        self.nepoch = args.nepoch

    def initialize(self):
        model = self.training.model

        util_nn.freeze_module(model.encoder)
        util_nn.unfreeze_module(model.classifier)

        model.encoder.eval()

    def next(self):
        return False

    def run(self, dataset):

        print(f'[note]: training classifier model, epochs={self.nepoch}, learning rate={self.learning_rate}')

        model = self.training.model

        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=256,
            shuffle=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        criterion = torch.nn.CrossEntropyLoss()

        for epoch in range(self.nepoch):
            total_loss = 0.0

            for past, future, traj_id, center, label in dataloader:

                # --! align labels with window boundaries
                label = label[model.cov_nsample:-model.cov_nsample]
                label = label[model.cls_nsample:-model.cls_nsample]
    
                optimizer.zero_grad()

                o = model(past)
                loss = criterion(o.score, label)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
            if epoch % 20 == 0:
                print(f"\tepoch {epoch}, loss: {total_loss / len(dataloader):.6f}")

        print("")

