"""Generate the reference report for the supplied data and recorded run."""
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
import json
c=Canvas('Book_Rating_Report.pdf',pagesize=(595,842))
c.setTitle('Book rating prediction | Python Machine Learning')
c.setAuthor('AI-assisted reference project')
green='#12493F'
dark='#203C39'
gold='#995621'
def t(x,y,s,size=11,font='Helvetica',color=dark):
    c.setFillColor(HexColor(color));c.setFont(font,size);c.drawString(x,842-y,s)
def band(y,h,col='#E8F2ED'):
    c.setFillColor(HexColor(col));c.rect(48,842-y-h,499,h,fill=1,stroke=0)
def page(n,section,title):
    global y
    if n>1:
        print(n-1,y);assert y<792
        c.showPage()
    t(48,45,'FOLIO    /    PYTHON MACHINE LEARNING',10,'Helvetica-Bold',green)
    t(417,45,'BOOK RATINGS    /    0'+str(n),10,'Helvetica-Bold',green)
    band(59,1,green)
    t(48,96,section.upper(),10,'Helvetica-Bold',gold)
    t(48,139,title,30,'Times-Bold',green)
    band(792,1)
    t(48,812,'AI-generated reference study     /     Source: supplied books.csv',9)
    t(487,812,f'{n}   /   6',9)
    y=170
def p(s):
    global y
    for line in simpleSplit(s,'Helvetica',11.7,492):
        t(48,y,line,11.7);y+=17
    y+=12
def h(s):
    global y
    y+=9;t(48,y,s,17,'Times-Bold',green);y+=23
def table(rows,widths):
    global y
    for i,row in enumerate(rows):
        band(y-14,27,green if i==0 else ('#EBF3EF' if i%2 else '#F6F7F2'))
        for x,v in zip(widths,row):
            t(x,y+4,v,10.5,'Helvetica-Bold' if i==0 else 'Helvetica','#ffffff' if i==0 else dark)
        y+=27
    y+=18
def img(path,height):
    global y
    c.drawImage(path,48,842-y-height,499,height,preserveAspectRatio=True)
    y+=height+23
page(1,'Introduction','Book rating prediction')
p('Can publication details alone predict how readers will rate a book? This study estimates the average rating of each listed edition on a one-to-five-star scale. A publisher could use this estimate as a rough benchmark before reader feedback becomes available.')
h('A test on unseen titles')
p('The evaluation reserved 2,210 records for testing. A linear support vector regression model reduced mean absolute error by 19.9% compared with assigning every book the median training rating of 3.96 stars.')
table([['Test measure','Median benchmark','Linear SVR'],['Mean absolute error','0.221 stars','0.177 stars'],['Root mean squared error','0.289 stars','0.246 stars'],['R-squared','-0.007','0.272']],[60,275,428])
h('What the estimate means')
p('The target is the average reported by readers in this dataset. Individual readers can disagree, and a book with few ratings can have an unstable average. The model gives every edition equal weight, regardless of its popularity.')
p('For The Known World, the web application returned 3.94 stars. The recorded average was 3.83. This example illustrates how the estimate is read. The full test set provides the evidence for performance.')
h('Project materials')
p('The supplied project brief defines the task. The supplied CSV is the only data source. The repository location provided for the project is linked below.')
url='https://github.com/Deoalester/Book-rating-prediction-'
t(48,y,url,11,'Helvetica-Bold',green);c.linkURL(url,(48,842-y-3,420,842-y+13));y+=24
page(2,'Methodology    /    Exploratory data analysis','What the records contain')
p('The CSV has 11,128 lines including its header, giving 11,127 book records and 12 fields. Four rows contain an unquoted comma in the author field. Joining the two fragments restored the expected column order for IDs 12224, 16914, 22128 and 34889. All book IDs were unique.')
h('Decisions about incomplete records')
p('All 26 records with a zero average also had zero ratings. These rows were excluded because zero falls outside the assumed rating scale. Another 55 records reported a positive average despite a zero count. Their labels were retained, but this inconsistency limits confidence in them.')
p('Seventy-six original entries listed zero pages. A separate indicator marks these entries. Two dates, November 31, 2000 and June 31, 1982, are invalid. Both have a usable year, so day and month were discarded for every record.')
img('distributions.png',165)
h('Why the median is a strong benchmark')
p('In the training sample, the middle half of ratings fell between 3.78 and 4.14. The mean was 3.945 and the standard deviation was 0.299. A constant prediction near four can therefore perform well even when it ignores the book entirely.')
p('The median book had 753 ratings, while the largest count reached 4,597,666. The right chart uses a logarithmic scale to show rare and popular books together. Rating volumes are used only for analysis.')
page(3,'Methodology    /    Feature engineering and selection','From six inputs to model features')
p('The input form asks for title, contributors, publisher, language, publication year and page count. The training script and server share the same transformation function, so both interpret an input in the same way.')
table([['Input','Representation','Reason'],['Page count','Log(pages + 1) and zero flag','Reduce the effect of long books'],['Publication year','Standardized numeric value','Represent publication period'],['Contributors','First contributor and count','Capture recurring contributors'],['Publisher','One indicator per publisher','Represent catalogue patterns'],['Language','Merged English variants','Reduce duplicate labels'],['Title','Word count, # marker, series, text','Capture recurring phrases']],[57,157,362])
h('How the text is processed')
p('Lowercasing and whitespace normalization reduce spelling variation. The first slash-separated contributor serves as the lead author. A pattern such as (Series Name #2) supplies a series label. This rule misses series written in other formats.')
p('The full model uses TF-IDF weights for single words and adjacent word pairs that occur in at least two training documents. Words common across many titles receive less weight. Unseen categories and words contribute no learned indicator or word weight.')
h('Which columns were excluded?')
p('Book ID and both ISBN fields identify particular editions. They provide little basis for estimating a new title. Ratings and review counts accumulate after release, so using them would change the intended prediction task.')
p('The comparison on the next page isolates the value of credit and series information by adding these fields to a basic model before testing title words.')
page(4,'Methodology    /    Model comparison','Choosing the prediction model')
p('After filtering, 11,101 rows remained. Titles were normalized by removing punctuation, spaces and differences in case. A grouped split with seed 42 reserved 2,050 title groups for testing. The other 8,199 groups contained 8,891 training records.')
p('Five-fold grouped cross-validation kept matching normalized titles together. Each fold learned its own scaling, vocabulary and category mappings. Different subtitles or translations can still separate editions of the same work.')
h('Mean validation scores across five folds')
m=json.load(open('metrics.json'))
table([['Model','MAE','MAE SD','RMSE','R-squared']]+[[k]+[f'{s[i]:.4f}' for i in [0,3,1,2]] for k,s in m['cv'].items()],[60,218,292,380,462])
p('MAE is the average absolute miss in stars. SD measures how much fold MAE varied. RMSE gives more weight to large misses. Higher R-squared indicates more variation explained relative to predicting the evaluation mean.')
h('Why linear SVR was selected')
p('Basic ridge used numerical features and language. Adding lead author, publisher and series reduced MAE from 0.2206 to 0.1855. Adding title words to ridge did not improve MAE at either penalty strength tested (alpha 1 and 3).')
p('Linear SVR used all features, C = 0.12 and an error tolerance of 0.03 stars. It had the lowest mean MAE, the primary criterion. Its advantage over credits ridge was about 0.0016 stars, smaller than the variation across folds. Full ridge at alpha 3 had the lowest RMSE.')
page(5,'Results    /    Held-out evaluation','Where predictions fall short')
p('The selected pipeline was fitted on the 8,891 training records and evaluated once on the held-out set. It predicted within a quarter star for 76.1% of books. The 90th percentile of absolute error was 0.392 stars.')
h('Error by author history and rating volume')
table([['Test subset','Records','Mean absolute error'],['Lead author seen in training','1,589','0.152 stars'],['Lead author unseen in training','621','0.243 stars'],['At least ten ratings','2,079','0.168 stars'],['Fewer than ten ratings','131','0.321 stars']],[60,305,392])
p('The first two rows split the test sample by author. The last two split the same sample by rating volume. Each comparison describes an association. For instance, authors with few ratings may also have fewer books in the training data.')
h('Interpreting individual errors')
table([['Book','Actual','Estimate','Direction'],['The Known World','3.83','3.94','High by 0.11'],['The Ultimate Hitchhiker’s Guide...','4.38','4.22','Low by 0.16'],['Bryson’s Dictionary of Troublesome Words...','3.87','4.05','High by 0.18']],[58,309,373,450])
p('Predictions ranged from 3.37 to 4.63. This narrow range helps explain why the model can have a small typical error while explaining only 27.2% of test variance. It is poorly suited to identifying unusually low or exceptionally high ratings.')
p('For practical use, estimates a few hundredths of a star apart should be treated as similar. The displayed precision supports comparison with the CSV and does not imply that individual predictions are accurate to two decimals.')
page(6,'Deployment and conclusion','Using the prediction app')
p('Run python app.py in the project directory and open http://127.0.0.1:8000. The Python server validates six fields, loads the saved pipeline and returns an estimate bounded between one and five stars. The optional live card displays the same prediction.')
img('demo.png',280)
p('The sample above uses book ID 67 from the test set. The demo video sequences images returned by the running preview and prediction-card endpoints as the six fields are supplied. The actual rating is withheld from the application.')
h('Conclusion and next experiment')
p('Author, publisher and series indicators produced most of the improvement over the baseline. Accuracy fell for unfamiliar authors, and the historical data offer limited evidence for future releases. The latest training year is 2020.')
p('A useful next experiment would reserve entire authors for testing. A separate chronological split could test future releases. Each experiment should compare the median and the selected model on the same records and report the change in error.')
print(6,y);assert y<792
c.save()
