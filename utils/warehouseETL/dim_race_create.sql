CREATE TABLE EDB2Warehouse.dbo.Dim_Race (
    Race_SK INT IDENTITY(1,1) PRIMARY KEY,
    RaceID_Full VARCHAR(20),
    Year INT,
    MonthDay VARCHAR(4),
    JyoCD VARCHAR(2),              -- Course Code (Nakayama, Tokyo, etc.)
    RaceNum INT,
    
    -- Race Attributes
    RaceName NVARCHAR(100),
    Distance INT,
    TrackCode VARCHAR(2),          -- Turf, Dirt, etc.
    CourseKubunCode VARCHAR(2),    -- Inside/Outside, etc.
    GradeCode VARCHAR(1),          -- G1, G2, G3, etc.
    WeightCode VARCHAR(1),         -- Handicap, Special Weight, etc.
    
    Data_Usage_Type VARCHAR(10)    -- TRAIN, TEST, VERIFY
);