from __future__ import annotations

import torch
from torch import autograd


def gradient_penalty_vector(
    critic,
    real_vectors: torch.Tensor,
    fake_vectors: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    batch_size = real_vectors.shape[0]

    interpolation_weight = torch.rand(
        batch_size,
        1,
        device=real_vectors.device,
    )

    interpolated_vectors = (
        interpolation_weight * real_vectors +
        (1.0 - interpolation_weight) * fake_vectors
    ).requires_grad_(True)

    interpolated_scores = critic(
        interpolated_vectors,
        labels,
    )

    gradients = autograd.grad(
        outputs=interpolated_scores,
        inputs=interpolated_vectors,
        grad_outputs=torch.ones_like(
            interpolated_scores
        ),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradient_norm = gradients.reshape(
        batch_size,
        -1,
    ).norm(
        p=2,
        dim=1,
    )

    return (gradient_norm - 1.0).pow(2).mean()


def gradient_penalty_sequence(
    critic,
    real_sequences: torch.Tensor,
    fake_sequences: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    batch_size = real_sequences.shape[0]

    interpolation_weight = torch.rand(
        batch_size,
        1,
        1,
        device=real_sequences.device,
    )

    interpolated_sequences = (
        interpolation_weight * real_sequences +
        (1.0 - interpolation_weight) * fake_sequences
    ).requires_grad_(True)

    interpolated_scores = critic(
        interpolated_sequences,
        labels,
    )

    gradients = autograd.grad(
        outputs=interpolated_scores,
        inputs=interpolated_sequences,
        grad_outputs=torch.ones_like(
            interpolated_scores
        ),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradient_norm = gradients.reshape(
        batch_size,
        -1,
    ).norm(
        p=2,
        dim=1,
    )

    return (gradient_norm - 1.0).pow(2).mean()


def classwise_moment_loss(
    real_values: torch.Tensor,
    fake_values: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    loss = real_values.new_zeros(())
    used_classes = 0

    for class_label in (0, 1):
        class_mask = labels == class_label

        if class_mask.sum() < 2:
            continue

        real_class_values = real_values[class_mask]
        fake_class_values = fake_values[class_mask]

        real_mean = real_class_values.mean(
            dim=(0, 1)
        )
        fake_mean = fake_class_values.mean(
            dim=(0, 1)
        )

        real_std = real_class_values.std(
            dim=(0, 1),
            unbiased=False,
        )
        fake_std = fake_class_values.std(
            dim=(0, 1),
            unbiased=False,
        )

        loss = loss + (
            real_mean - fake_mean
        ).abs().mean() + (
            real_std - fake_std
        ).abs().mean()

        used_classes += 1

    if used_classes == 0:
        return loss

    return loss / used_classes


def classwise_correlation_loss(
    real_values: torch.Tensor,
    fake_values: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    loss = real_values.new_zeros(())
    used_classes = 0

    for class_label in (0, 1):
        class_mask = labels == class_label

        if class_mask.sum() < 2:
            continue

        real_flattened = real_values[class_mask].reshape(
            -1,
            real_values.shape[-1],
        )
        fake_flattened = fake_values[class_mask].reshape(
            -1,
            fake_values.shape[-1],
        )

        real_centered = real_flattened - real_flattened.mean(
            dim=0,
            keepdim=True,
        )
        fake_centered = fake_flattened - fake_flattened.mean(
            dim=0,
            keepdim=True,
        )

        real_denominator = torch.sqrt(
            real_centered.pow(2).sum(
                dim=0,
                keepdim=True,
            ).transpose(0, 1) *
            real_centered.pow(2).sum(
                dim=0,
                keepdim=True,
            )
        ).clamp_min(epsilon)

        fake_denominator = torch.sqrt(
            fake_centered.pow(2).sum(
                dim=0,
                keepdim=True,
            ).transpose(0, 1) *
            fake_centered.pow(2).sum(
                dim=0,
                keepdim=True,
            )
        ).clamp_min(epsilon)

        real_correlation = (
            real_centered.transpose(0, 1) @
            real_centered
        ) / real_denominator

        fake_correlation = (
            fake_centered.transpose(0, 1) @
            fake_centered
        ) / fake_denominator

        loss = loss + (
            real_correlation - fake_correlation
        ).abs().mean()

        used_classes += 1

    if used_classes == 0:
        return loss

    return loss / used_classes


def class_condition_effect_loss(
    real_values: torch.Tensor,
    fake_values: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    rest_mask = labels == 0
    stress_mask = labels == 1

    if rest_mask.sum() < 1 or stress_mask.sum() < 1:
        return real_values.new_zeros(())

    real_effect = (
        real_values[stress_mask].mean(
            dim=(0, 1)
        ) -
        real_values[rest_mask].mean(
            dim=(0, 1)
        )
    )

    fake_effect = (
        fake_values[stress_mask].mean(
            dim=(0, 1)
        ) -
        fake_values[rest_mask].mean(
            dim=(0, 1)
        )
    )

    return (real_effect - fake_effect).abs().mean()


def residual_dynamics_loss(
    real_residuals: torch.Tensor,
    fake_residuals: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    real_deltas = real_residuals[:, 1:] - real_residuals[:, :-1]
    fake_deltas = fake_residuals[:, 1:] - fake_residuals[:, :-1]

    loss = real_residuals.new_zeros(())
    used_classes = 0

    for class_label in (0, 1):
        class_mask = labels == class_label

        if class_mask.sum() < 2:
            continue

        real_class_deltas = real_deltas[class_mask]
        fake_class_deltas = fake_deltas[class_mask]

        real_delta_std = real_class_deltas.std(
            dim=(0, 1),
            unbiased=False,
        )
        fake_delta_std = fake_class_deltas.std(
            dim=(0, 1),
            unbiased=False,
        )

        real_lag_one = (
            real_residuals[class_mask, 1:] *
            real_residuals[class_mask, :-1]
        ).mean(
            dim=(0, 1)
        )

        fake_lag_one = (
            fake_residuals[class_mask, 1:] *
            fake_residuals[class_mask, :-1]
        ).mean(
            dim=(0, 1)
        )

        loss = loss + (
            real_delta_std - fake_delta_std
        ).abs().mean() + (
            real_lag_one - fake_lag_one
        ).abs().mean()

        used_classes += 1

    if used_classes == 0:
        return loss

    return loss / used_classes


def diversity_ratio_loss(
    real_values: torch.Tensor,
    fake_values: torch.Tensor,
    labels: torch.Tensor,
    minimum_ratio: float = 0.75,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    loss = real_values.new_zeros(())
    used_classes = 0

    for class_label in (0, 1):
        class_mask = labels == class_label

        if class_mask.sum() < 2:
            continue

        real_std = real_values[class_mask].std(
            dim=(0, 1),
            unbiased=False,
        )
        fake_std = fake_values[class_mask].std(
            dim=(0, 1),
            unbiased=False,
        )

        diversity_ratio = fake_std / real_std.clamp_min(
            epsilon
        )

        loss = loss + torch.relu(
            minimum_ratio - diversity_ratio
        ).mean()

        used_classes += 1

    if used_classes == 0:
        return loss

    return loss / used_classes


def classwise_residual_amplitude_loss(
    real_residuals: torch.Tensor,
    fake_residuals: torch.Tensor,
    labels: torch.Tensor,
    channel_weights: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    if real_residuals.ndim != 3:
        raise ValueError(
            "real_residuals must have shape "
            "(batch, time, channels)."
        )

    if fake_residuals.shape != real_residuals.shape:
        raise ValueError(
            "fake_residuals must match "
            "real_residuals shape."
        )

    if labels.ndim != 1:
        raise ValueError(
            "labels must have shape (batch,)."
        )

    if labels.shape[0] != real_residuals.shape[0]:
        raise ValueError(
            "labels batch size must match residuals."
        )

    n_channels = real_residuals.shape[
        2
    ]

    if channel_weights is None:
        channel_weights = torch.ones(
            n_channels,
            device=real_residuals.device,
            dtype=real_residuals.dtype,
        )
    else:
        channel_weights = channel_weights.to(
            device=real_residuals.device,
            dtype=real_residuals.dtype,
        )

    if channel_weights.shape != (
        n_channels,
    ):
        raise ValueError(
            "channel_weights must have shape "
            "(channels,)."
        )

    if torch.any(
        channel_weights <= 0
    ):
        raise ValueError(
            "channel_weights must be positive."
        )

    normalized_weights = (
        channel_weights /
        channel_weights.sum()
    )

    loss = real_residuals.new_zeros(())
    used_classes = 0

    for class_label in (0, 1):
        class_mask = labels == class_label

        if class_mask.sum() < 2:
            continue

        real_per_window_std = real_residuals[
            class_mask
        ].std(
            dim=1,
            unbiased=False,
        )

        fake_per_window_std = fake_residuals[
            class_mask
        ].std(
            dim=1,
            unbiased=False,
        )

        real_target_std = real_per_window_std.mean(
            dim=0
        )

        fake_target_std = fake_per_window_std.mean(
            dim=0
        )

        relative_error = (
            fake_target_std -
            real_target_std
        ).abs() / real_target_std.clamp_min(
            epsilon
        )

        loss = loss + (
            normalized_weights *
            relative_error
        ).sum()

        used_classes += 1

    if used_classes == 0:
        return loss

    return loss / used_classes

def eda_residual_tail_and_dynamics_loss(
    real_normalized_residuals: torch.Tensor,
    fake_normalized_residuals: torch.Tensor,
    labels: torch.Tensor,
    eda_channel_index: int,
    quantiles: tuple[float, ...] = (
        0.50,
        0.75,
        0.90,
    ),
    minimum_scale: float = 1e-2,
    max_relative_error: float = 5.0,
) -> torch.Tensor:
    if real_normalized_residuals.ndim != 3:
        raise ValueError(
            "real_normalized_residuals must have shape "
            "(batch, time, channels)."
        )

    if (
        fake_normalized_residuals.shape !=
        real_normalized_residuals.shape
    ):
        raise ValueError(
            "fake_normalized_residuals must match "
            "real_normalized_residuals shape."
        )

    if labels.ndim != 1:
        raise ValueError(
            "labels must have shape (batch,)."
        )

    if labels.shape[0] != real_normalized_residuals.shape[0]:
        raise ValueError(
            "labels batch size must match residual batch size."
        )

    n_channels = int(
        real_normalized_residuals.shape[-1]
    )

    if not 0 <= eda_channel_index < n_channels:
        raise ValueError(
            "eda_channel_index is outside the channel range."
        )

    if len(quantiles) == 0:
        raise ValueError(
            "quantiles must contain at least one value."
        )

    if any(
        not 0.0 < quantile < 1.0
        for quantile in quantiles
    ):
        raise ValueError(
            "All quantiles must lie strictly between 0 and 1."
        )

    if minimum_scale <= 0.0:
        raise ValueError(
            "minimum_scale must be strictly positive."
        )

    if max_relative_error <= 0.0:
        raise ValueError(
            "max_relative_error must be strictly positive."
        )

    quantile_tensor = torch.tensor(
        quantiles,
        device=real_normalized_residuals.device,
        dtype=real_normalized_residuals.dtype,
    )

    total_loss = real_normalized_residuals.new_zeros(())
    used_classes = 0

    for class_label in (0, 1):
        class_mask = labels == class_label

        if class_mask.sum() < 2:
            continue

        real_eda = real_normalized_residuals[
            class_mask,
            :,
            eda_channel_index,
        ]

        fake_eda = fake_normalized_residuals[
            class_mask,
            :,
            eda_channel_index,
        ]

        real_window_std = real_eda.std(
            dim=1,
            unbiased=False,
        )

        fake_window_std = fake_eda.std(
            dim=1,
            unbiased=False,
        )

        real_window_diff = (
            real_eda[:, 1:] -
            real_eda[:, :-1]
        ).abs().mean(
            dim=1
        )

        fake_window_diff = (
            fake_eda[:, 1:] -
            fake_eda[:, :-1]
        ).abs().mean(
            dim=1
        )

        real_std_quantiles = torch.quantile(
            real_window_std,
            quantile_tensor,
        )

        fake_std_quantiles = torch.quantile(
            fake_window_std,
            quantile_tensor,
        )

        std_quantile_loss = (
            fake_std_quantiles -
            real_std_quantiles
        ).abs().mean() / real_std_quantiles.mean().clamp_min(
            minimum_scale
        )

        real_diff_quantiles = torch.quantile(
            real_window_diff,
            quantile_tensor,
        )

        fake_diff_quantiles = torch.quantile(
            fake_window_diff,
            quantile_tensor,
        )

        diff_quantile_loss = (
            fake_diff_quantiles -
            real_diff_quantiles
        ).abs().mean() / real_diff_quantiles.mean().clamp_min(
            minimum_scale
        )

        real_global_std = real_eda.reshape(-1).std(
            unbiased=False
        )

        fake_global_std = fake_eda.reshape(-1).std(
            unbiased=False
        )

        global_std_loss = (
            fake_global_std -
            real_global_std
        ).abs() / real_global_std.clamp_min(
            minimum_scale
        )

        raw_class_loss = (
            std_quantile_loss +
            diff_quantile_loss +
            global_std_loss
            )

        class_loss = (
            max_relative_error *
            torch.tanh(
                raw_class_loss /
                max_relative_error
                )
            )

        total_loss = (
            total_loss +
            class_loss
        )

        used_classes += 1

    if used_classes == 0:
        return total_loss

    return total_loss / used_classes

def classwise_baseline_moment_loss(
    real_baselines: torch.Tensor,
    fake_baselines: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    loss = real_baselines.new_zeros(())
    used_classes = 0

    for class_label in (0, 1):
        class_mask = labels == class_label

        if class_mask.sum() < 2:
            continue

        real_class = real_baselines[
            class_mask
        ]

        fake_class = fake_baselines[
            class_mask
        ]

        real_mean = real_class.mean(
            dim=0
        )

        fake_mean = fake_class.mean(
            dim=0
        )

        real_std = real_class.std(
            dim=0,
            unbiased=False,
        )

        fake_std = fake_class.std(
            dim=0,
            unbiased=False,
        )

        loss = loss + (
            real_mean -
            fake_mean
        ).abs().mean() + (
            real_std -
            fake_std
        ).abs().mean()

        used_classes += 1

    if used_classes == 0:
        return loss

    return loss / used_classes

def weighted_class_condition_effect_loss(
    real_values: torch.Tensor,
    fake_values: torch.Tensor,
    labels: torch.Tensor,
    channel_weights: torch.Tensor,
) -> torch.Tensor:
    if real_values.ndim != 3:
        raise ValueError(
            "real_values must have shape "
            "(batch, time, channels)."
        )


    if fake_values.shape != real_values.shape:
        raise ValueError(
            "fake_values must match real_values shape."
        )


    if labels.ndim != 1:
        raise ValueError(
            "labels must have shape (batch,)."
        )


    if labels.shape[0] != real_values.shape[0]:
        raise ValueError(
            "labels batch size must match real_values."
        )


    n_channels = int(
        real_values.shape[
            -1
        ]
    )


    channel_weights = channel_weights.to(
        device=real_values.device,
        dtype=real_values.dtype,
    )


    if channel_weights.shape != (
        n_channels,
    ):
        raise ValueError(
            "channel_weights must have shape "
            f"({n_channels},), got "
            f"{tuple(channel_weights.shape)}."
        )


    if torch.any(
        channel_weights <= 0
    ):
        raise ValueError(
            "channel_weights must be positive."
        )


    rest_mask = labels == 0

    stress_mask = labels == 1


    if (
        rest_mask.sum() < 1 or
        stress_mask.sum() < 1
    ):
        return real_values.new_zeros(())


    real_effect = (
        real_values[
            stress_mask
        ].mean(
            dim=(0, 1)
        ) -
        real_values[
            rest_mask
        ].mean(
            dim=(0, 1)
        )
    )


    fake_effect = (
        fake_values[
            stress_mask
        ].mean(
            dim=(0, 1)
        ) -
        fake_values[
            rest_mask
        ].mean(
            dim=(0, 1)
        )
    )


    absolute_error = (
        real_effect -
        fake_effect
    ).abs()


    normalized_weights = (
        channel_weights /
        channel_weights.sum()
    )


    return (
        normalized_weights *
        absolute_error
    ).sum()

def classwise_residual_autocorrelation_loss(
    real_residuals: torch.Tensor,
    fake_residuals: torch.Tensor,
    labels: torch.Tensor,
    channel_weights: torch.Tensor | None = None,
    lags: tuple[int, ...] = (
        1,
        5,
        10,
    ),
    epsilon: float = 1e-6,
) -> torch.Tensor:
    if real_residuals.ndim != 3:
        raise ValueError(
            "real_residuals must have shape "
            "(batch, time, channels)."
        )


    if fake_residuals.shape != real_residuals.shape:
        raise ValueError(
            "fake_residuals must match real_residuals shape."
        )


    if labels.ndim != 1:
        raise ValueError(
            "labels must have shape (batch,)."
        )


    if labels.shape[0] != real_residuals.shape[0]:
        raise ValueError(
            "labels batch size must match residuals."
        )


    if len(lags) == 0:
        raise ValueError(
            "lags must contain at least one lag."
        )


    if any(
        (
            not isinstance(
                lag,
                int,
            )
            or lag <= 0
            or lag >= real_residuals.shape[1]
        )
        for lag in lags
    ):
        raise ValueError(
            "Every lag must be an integer in the range "
            "[1, sequence_length - 1]."
        )


    n_channels = int(
        real_residuals.shape[
            -1
        ]
    )


    if channel_weights is None:
        channel_weights = torch.ones(
            n_channels,
            device=real_residuals.device,
            dtype=real_residuals.dtype,
        )

    else:
        channel_weights = channel_weights.to(
            device=real_residuals.device,
            dtype=real_residuals.dtype,
        )


    if channel_weights.shape != (
        n_channels,
    ):
        raise ValueError(
            "channel_weights must have shape "
            f"({n_channels},)."
        )


    if torch.any(
        channel_weights <= 0
    ):
        raise ValueError(
            "channel_weights must contain only positive values."
        )


    normalized_weights = (
        channel_weights /
        channel_weights.sum()
    )


    total_loss = real_residuals.new_zeros(())

    used_classes = 0


    for class_label in (
        0,
        1,
    ):
        class_mask = labels == class_label


        if class_mask.sum() < 2:
            continue


        real_class = real_residuals[
            class_mask
        ]

        fake_class = fake_residuals[
            class_mask
        ]


        class_loss = real_residuals.new_zeros(())


        for lag in lags:
            real_left = real_class[
                :,
                :-lag,
                :,
            ]

            real_right = real_class[
                :,
                lag:,
                :,
            ]

            fake_left = fake_class[
                :,
                :-lag,
                :,
            ]

            fake_right = fake_class[
                :,
                lag:,
                :,
            ]


            real_left_centered = (
                real_left -
                real_left.mean(
                    dim=(0, 1),
                    keepdim=True,
                )
            )

            real_right_centered = (
                real_right -
                real_right.mean(
                    dim=(0, 1),
                    keepdim=True,
                )
            )

            fake_left_centered = (
                fake_left -
                fake_left.mean(
                    dim=(0, 1),
                    keepdim=True,
                )
            )

            fake_right_centered = (
                fake_right -
                fake_right.mean(
                    dim=(0, 1),
                    keepdim=True,
                )
            )


            real_acf = (
                real_left_centered *
                real_right_centered
            ).mean(
                dim=(0, 1)
            ) / (
                real_left_centered.pow(
                    2
                ).mean(
                    dim=(0, 1)
                ).sqrt()
                *
                real_right_centered.pow(
                    2
                ).mean(
                    dim=(0, 1)
                ).sqrt()
            ).clamp_min(
                epsilon
            )


            fake_acf = (
                fake_left_centered *
                fake_right_centered
            ).mean(
                dim=(0, 1)
            ) / (
                fake_left_centered.pow(
                    2
                ).mean(
                    dim=(0, 1)
                ).sqrt()
                *
                fake_right_centered.pow(
                    2
                ).mean(
                    dim=(0, 1)
                ).sqrt()
            ).clamp_min(
                epsilon
            )


            class_loss = (
                class_loss
                +
                (
                    normalized_weights *
                    (
                        real_acf -
                        fake_acf
                    ).abs()
                ).sum()
            )


        total_loss = (
            total_loss +
            class_loss / len(
                lags
            )
        )

        used_classes += 1


    if used_classes == 0:
        return total_loss


    return total_loss / used_classes

def weighted_classwise_baseline_moment_loss(
    real_baselines: torch.Tensor,
    fake_baselines: torch.Tensor,
    labels: torch.Tensor,
    channel_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if real_baselines.ndim != 2:
        raise ValueError(
            "real_baselines must have shape (batch, channels)."
        )

    if fake_baselines.shape != real_baselines.shape:
        raise ValueError(
            "fake_baselines must match real_baselines shape."
        )

    if labels.ndim != 1:
        raise ValueError(
            "labels must have shape (batch,)."
        )

    if labels.shape[0] != real_baselines.shape[0]:
        raise ValueError(
            "labels batch size must match baselines."
        )

    n_channels = int(
        real_baselines.shape[-1]
    )

    if channel_weights is None:
        channel_weights = torch.ones(
            n_channels,
            dtype=real_baselines.dtype,
            device=real_baselines.device,
        )
    else:
        channel_weights = channel_weights.to(
            dtype=real_baselines.dtype,
            device=real_baselines.device,
        )

    if channel_weights.shape != (
        n_channels,
    ):
        raise ValueError(
            "channel_weights must have shape "
            f"({n_channels},)."
        )

    if torch.any(
        channel_weights <= 0
    ):
        raise ValueError(
            "channel_weights must contain only positive values."
        )

    normalized_weights = (
        channel_weights /
        channel_weights.sum()
    )

    total_loss = real_baselines.new_zeros(())

    used_classes = 0

    for class_label in (
        0,
        1,
    ):
        class_mask = labels == class_label

        if class_mask.sum() < 2:
            continue

        real_class = real_baselines[
            class_mask
        ]

        fake_class = fake_baselines[
            class_mask
        ]

        mean_error = (
            real_class.mean(dim=0)
            -
            fake_class.mean(dim=0)
        ).abs()

        std_error = (
            real_class.std(
                dim=0,
                unbiased=False,
            )
            -
            fake_class.std(
                dim=0,
                unbiased=False,
            )
        ).abs()

        total_loss = (
            total_loss
            +
            (
                normalized_weights *
                (
                    mean_error +
                    std_error
                )
            ).sum()
        )

        used_classes += 1

    if used_classes == 0:
        return total_loss

    return total_loss / used_classes