from pydantic import BaseModel, ConfigDict, Field, field_validator

from server.config import GENDER_LOOKUP


class PredictRequest(BaseModel):
    """Input features required for a customer churn prediction."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "CreditScore": 619,
                "Gender": "Female",
                "Age": 42,
                "Tenure": 2,
                "Balance": 0.0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 101348.88,
            }
        }
    )

    CreditScore: int = Field(..., ge=0)
    Gender: str | int
    Age: int = Field(..., gt=0)
    Tenure: int = Field(..., ge=0)
    Balance: float = Field(..., ge=0)
    NumOfProducts: int = Field(..., ge=1)
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float = Field(..., ge=0)

    @field_validator("Gender")
    @classmethod
    def validate_gender(cls, value: str | int) -> int:
        if isinstance(value, bool):
            raise ValueError("Gender must be 'Female', 'Male', 0, or 1.")
        key = str(value).strip().lower()
        if key not in GENDER_LOOKUP:
            raise ValueError("Gender must be 'Female', 'Male', 0, or 1.")
        return GENDER_LOOKUP[key]


class PredictResponse(BaseModel):
    """Prediction response returned by the /predict endpoint."""

    prediction: int
    churn: bool
    probability: float


class HealthResponse(BaseModel):
    """Service readiness payload returned by the /health endpoint."""

    status: str
    model_loaded: bool
    model_path: str
    model_source: str = "local"
