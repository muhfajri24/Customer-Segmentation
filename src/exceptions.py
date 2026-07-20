"""Domain-specific errors exposed by reusable project modules."""

class CustomerSegmentationError(Exception):
    """Base error for expected project failures."""

class DatasetNotFoundError(CustomerSegmentationError, FileNotFoundError):
    """Raised when the configured dataset is unavailable."""

class DatasetSchemaError(CustomerSegmentationError, ValueError):
    """Raised when customer data violates the required schema."""

class ScenarioConfigurationError(CustomerSegmentationError, ValueError):
    """Raised for an unknown or unsafe feature scenario."""

class InvalidClusterCountError(CustomerSegmentationError, ValueError):
    """Raised when K is invalid for the available sample size."""

class ArtifactCompatibilityError(CustomerSegmentationError, ValueError):
    """Raised when saved model artifacts disagree with metadata."""


class ArtifactNotFoundError(CustomerSegmentationError, FileNotFoundError):
    """Raised when one or more required model artifacts are unavailable."""


class InvalidMatcherInputError(CustomerSegmentationError, ValueError):
    """Raised when customer matcher input is outside the supported range."""
