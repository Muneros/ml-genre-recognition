from meanstd import mean_and_std_feature_extraction
from mfcc import mfcc_extraction, plot_mfcc,normalize_mfcc
from meanstd import meanstd
e=mfcc_extraction("songs/cloudyfield.wav")
print(meanstd("songs/cloudyfield.wav"))
plot_mfcc(e)
