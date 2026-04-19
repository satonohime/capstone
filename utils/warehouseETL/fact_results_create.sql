CREATE TABLE Fact_Results (
    Fact_SK BIGINT IDENTITY(1,1) PRIMARY KEY,

    Race_SK INT NOT NULL,
    Horse_SK INT NOT NULL,
    JockeyCode INT, --Create Dim_Jockey later
    
    Umaban INT,
    KakuteiJyuni INT,         --Finish Position, 0 = did not rank
    Time_Seconds DECIMAL(6,2), --Convert the Time string to a number
    BaTaijyu INT,             -- Horse Weight
    ZogenSa INT,              -- Weight Change
    Futan DECIMAL(4,1),       -- Weight Carried (Jockey)
    Ninki INT,                -- Popularity Rank

    Data_Usage_Type VARCHAR(10)
);