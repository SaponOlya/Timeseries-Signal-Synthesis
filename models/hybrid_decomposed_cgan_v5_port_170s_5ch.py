from __future__ import annotations


import torch

from torch import nn



class ConditionalBaselineGenerator(
    nn.Module,
):
    def __init__(
        self,
        noise_dim: int,
        n_classes: int = 2,
        label_embed_dim: int = 8,
        hidden_dim: int = 128,
        n_channels: int = 5,
    ):
        super().__init__()


        self.noise_dim = noise_dim

        self.n_channels = n_channels


        self.label_embedding = nn.Embedding(
            n_classes,
            label_embed_dim,
        )


        self.network = nn.Sequential(
            nn.Linear(
                noise_dim + label_embed_dim,
                hidden_dim,
            ),
            nn.LayerNorm(
                hidden_dim
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True,
            ),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.LayerNorm(
                hidden_dim
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True,
            ),
            nn.Linear(
                hidden_dim,
                n_channels,
            ),
        )


    def forward(
        self,
        global_noise: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if global_noise.ndim != 2:
            raise ValueError(
                "global_noise must have shape "
                "(batch, noise_dim)."
            )


        if global_noise.shape[1] != self.noise_dim:
            raise ValueError(
                "global_noise feature dimension mismatch."
            )


        if labels.ndim != 1:
            raise ValueError(
                "labels must have shape (batch,)."
            )


        if labels.shape[0] != global_noise.shape[0]:
            raise ValueError(
                "labels batch size must match global_noise."
            )


        label_vectors = self.label_embedding(
            labels
        )


        return self.network(
            torch.cat(
                [
                    global_noise,
                    label_vectors,
                ],
                dim=1,
            )
        )



class ConditionalVectorCritic(
    nn.Module,
):
    def __init__(
        self,
        input_dim: int,
        n_classes: int = 2,
        label_embed_dim: int = 8,
        hidden_dim: int = 128,
    ):
        super().__init__()


        self.input_dim = input_dim


        self.label_embedding = nn.Embedding(
            n_classes,
            label_embed_dim,
        )


        self.network = nn.Sequential(
            nn.Linear(
                input_dim + label_embed_dim,
                hidden_dim,
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True,
            ),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True,
            ),
            nn.Linear(
                hidden_dim,
                1,
            ),
        )


    def forward(
        self,
        vectors: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if vectors.ndim != 2:
            raise ValueError(
                "vectors must have shape "
                "(batch, input_dim)."
            )


        if vectors.shape[1] != self.input_dim:
            raise ValueError(
                "vectors feature dimension mismatch."
            )


        if labels.ndim != 1:
            raise ValueError(
                "labels must have shape (batch,)."
            )


        if labels.shape[0] != vectors.shape[0]:
            raise ValueError(
                "labels batch size must match vectors."
            )


        label_vectors = self.label_embedding(
            labels
        )


        return self.network(
            torch.cat(
                [
                    vectors,
                    label_vectors,
                ],
                dim=1,
            )
        ).squeeze(
            dim=1
        )



class ConditionalSequenceCritic(
    nn.Module,
):
    def __init__(
        self,
        n_channels: int = 5,
        n_classes: int = 2,
        label_embed_dim: int = 8,
        hidden_dim: int = 96,
        n_layers: int = 2,
        sequence_length: int = 170,
    ):
        super().__init__()


        self.n_channels = n_channels

        self.label_embed_dim = label_embed_dim

        self.sequence_length = sequence_length


        self.label_embedding = nn.Embedding(
            n_classes,
            label_embed_dim,
        )


        self.lstm = nn.LSTM(
            input_size=(
                n_channels +
                label_embed_dim
            ),
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=(
                0.10
                if n_layers > 1
                else 0.0
            ),
            bidirectional=True,
        )


        self.score_head = nn.Sequential(
            nn.Linear(
                hidden_dim * 2,
                hidden_dim,
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True,
            ),
            nn.Linear(
                hidden_dim,
                1,
            ),
        )


    def forward(
        self,
        sequences: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if sequences.ndim != 3:
            raise ValueError(
                "sequences must have shape "
                "(batch, sequence_length, n_channels)."
            )


        if labels.ndim != 1:
            raise ValueError(
                "labels must have shape (batch,)."
            )


        (
            batch_size,
            sequence_length,
            n_channels,
        ) = sequences.shape


        if sequence_length != self.sequence_length:
            raise ValueError(
                f"Expected sequence length "
                f"{self.sequence_length}, got "
                f"{sequence_length}."
            )


        if n_channels != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} channels, "
                f"got {n_channels}."
            )


        if labels.shape[0] != batch_size:
            raise ValueError(
                "labels batch size must match sequences."
            )


        label_vectors = self.label_embedding(
            labels
        )


        repeated_labels = label_vectors.unsqueeze(
            dim=1
        ).expand(
            batch_size,
            sequence_length,
            self.label_embed_dim,
        )


        _, (
            hidden_states,
            _,
        ) = self.lstm(
            torch.cat(
                [
                    sequences,
                    repeated_labels,
                ],
                dim=2,
            )
        )


        final_bidirectional_state = torch.cat(
            [
                hidden_states[-2],
                hidden_states[-1],
            ],
            dim=1,
        )


        return self.score_head(
            final_bidirectional_state
        ).squeeze(
            dim=1
        )



class ConditionalResidualGenerator(
    nn.Module,
):
    def __init__(
        self,
        sequence_noise_dim: int,
        global_noise_dim: int,
        n_classes: int = 2,
        label_embed_dim: int = 8,
        hidden_dim: int = 96,
        n_layers: int = 2,
        n_channels: int = 5,
        sequence_length: int = 170,
        initial_residual_gains=None,
    ):
        super().__init__()


        if n_channels < 1:
            raise ValueError(
                "n_channels must be positive."
            )


        if initial_residual_gains is None:
            initial_residual_gains = [
                3.0,
                2.0,
                1.7,
                4.0,
                3.0,
            ]


        if len(
            initial_residual_gains
        ) != n_channels:
            raise ValueError(
                "initial_residual_gains must contain "
                "one value for every channel."
            )


        initial_residual_gains = torch.as_tensor(
            initial_residual_gains,
            dtype=torch.float32,
        )


        if torch.any(
            initial_residual_gains <= 0
        ):
            raise ValueError(
                "All initial_residual_gains must be positive."
            )


        self.sequence_noise_dim = (
            sequence_noise_dim
        )

        self.global_noise_dim = (
            global_noise_dim
        )

        self.label_embed_dim = (
            label_embed_dim
        )

        self.hidden_dim = hidden_dim

        self.n_layers = n_layers

        self.n_channels = n_channels

        self.sequence_length = sequence_length


        self.label_embedding = nn.Embedding(
            n_classes,
            label_embed_dim,
        )


        self.lstm = nn.LSTM(
            input_size=(
                sequence_noise_dim +
                global_noise_dim +
                label_embed_dim
            ),
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=(
                0.10
                if n_layers > 1
                else 0.0
            ),
        )


        self.initial_state_network = nn.Sequential(
            nn.Linear(
                global_noise_dim +
                label_embed_dim,
                hidden_dim *
                n_layers *
                2,
            ),
            nn.Tanh(),
        )


        self.shared_feature_norm = nn.LayerNorm(
            hidden_dim
        )


        self.output_head = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.LeakyReLU(
                0.2,
                inplace=True,
            ),
            nn.Linear(
                hidden_dim,
                n_channels,
            ),
        )


        self.log_residual_gains = nn.Parameter(
            initial_residual_gains.log().view(
                1,
                1,
                n_channels,
            )
        )


    def residual_gains(
        self,
    ) -> torch.Tensor:
        return torch.exp(
            self.log_residual_gains
        )


    def forward(
        self,
        sequence_noise: torch.Tensor,
        global_noise: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if sequence_noise.ndim != 3:
            raise ValueError(
                "sequence_noise must have shape "
                "(batch, sequence_length, "
                "sequence_noise_dim)."
            )


        if global_noise.ndim != 2:
            raise ValueError(
                "global_noise must have shape "
                "(batch, global_noise_dim)."
            )


        (
            batch_size,
            sequence_length,
            noise_dim,
        ) = sequence_noise.shape


        if sequence_length != self.sequence_length:
            raise ValueError(
                "sequence_noise length mismatch."
            )


        if noise_dim != self.sequence_noise_dim:
            raise ValueError(
                "sequence_noise feature dimension mismatch."
            )


        if global_noise.shape != (
            batch_size,
            self.global_noise_dim,
        ):
            raise ValueError(
                "global_noise shape mismatch."
            )


        if (
            labels.ndim != 1 or
            labels.shape[0] != batch_size
        ):
            raise ValueError(
                "labels must have shape (batch,)."
            )


        label_vectors = self.label_embedding(
            labels
        )


        conditioning_vector = torch.cat(
            [
                global_noise,
                label_vectors,
            ],
            dim=1,
        )


        initial_state = self.initial_state_network(
            conditioning_vector
        )


        initial_hidden, initial_cell = torch.chunk(
            initial_state,
            chunks=2,
            dim=1,
        )


        initial_hidden = initial_hidden.reshape(
            batch_size,
            self.n_layers,
            self.hidden_dim,
        ).transpose(
            0,
            1,
        ).contiguous()


        initial_cell = initial_cell.reshape(
            batch_size,
            self.n_layers,
            self.hidden_dim,
        ).transpose(
            0,
            1,
        ).contiguous()


        repeated_global_noise = global_noise.unsqueeze(
            dim=1
        ).expand(
            batch_size,
            sequence_length,
            self.global_noise_dim,
        )


        repeated_labels = label_vectors.unsqueeze(
            dim=1
        ).expand(
            batch_size,
            sequence_length,
            self.label_embed_dim,
        )


        lstm_input = torch.cat(
            [
                sequence_noise,
                repeated_global_noise,
                repeated_labels,
            ],
            dim=2,
        )


        lstm_output, _ = self.lstm(
            lstm_input,
            (
                initial_hidden,
                initial_cell,
            ),
        )


        shared_features = self.shared_feature_norm(
            lstm_output
        )


        raw_output = self.output_head(
            shared_features
        )


        return (
            raw_output *
            self.residual_gains()
        )



def remove_residual_mean_and_slope(
    residuals: torch.Tensor,
    centered_time: torch.Tensor,
) -> torch.Tensor:
    if residuals.ndim != 3:
        raise ValueError(
            "residuals must have shape "
            "(batch, time, channels)."
        )


    if centered_time.ndim != 1:
        raise ValueError(
            "centered_time must have shape (time,)."
        )


    if residuals.shape[1] != centered_time.shape[0]:
        raise ValueError(
            "Residual time dimension mismatch."
        )


    centered_residuals = residuals - residuals.mean(
        dim=1,
        keepdim=True,
    )


    denominator = centered_time.pow(
        2
    ).sum().clamp_min(
        1e-8
    )


    residual_slopes = (
        centered_residuals *
        centered_time.reshape(
            1,
            -1,
            1,
        )
    ).sum(
        dim=1,
        keepdim=True,
    ) / denominator


    return (
        centered_residuals -
        residual_slopes *
        centered_time.reshape(
            1,
            -1,
            1,
        )
    )



def reconstruct_hybrid_window(
    baselines: torch.Tensor,
    sampled_slopes: torch.Tensor,
    normalized_residuals: torch.Tensor,
    residual_scales: torch.Tensor,
    centered_time: torch.Tensor,
) -> torch.Tensor:
    if baselines.ndim != 2:
        raise ValueError(
            "baselines must have shape "
            "(batch, channels)."
        )


    if sampled_slopes.shape != baselines.shape:
        raise ValueError(
            "sampled_slopes must match baselines."
        )


    if normalized_residuals.ndim != 3:
        raise ValueError(
            "normalized_residuals must have shape "
            "(batch, time, channels)."
        )


    (
        batch_size,
        sequence_length,
        n_channels,
    ) = normalized_residuals.shape


    if baselines.shape != (
        batch_size,
        n_channels,
    ):
        raise ValueError(
            "Baseline/residual shape mismatch."
        )


    if residual_scales.shape != (
        n_channels,
    ):
        raise ValueError(
            "residual_scales must have shape "
            "(channels,)."
        )


    if centered_time.shape != (
        sequence_length,
    ):
        raise ValueError(
            "centered_time shape mismatch."
        )


    residuals = (
        normalized_residuals *
        residual_scales.reshape(
            1,
            1,
            -1,
        )
    )


    return (
        baselines.unsqueeze(
            dim=1
        ) +
        sampled_slopes.unsqueeze(
            dim=1
        ) *
        centered_time.reshape(
            1,
            -1,
            1,
        ) +
        residuals
    )