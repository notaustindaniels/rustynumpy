"""`busdaycalendar`, the business day functions, `datetime_data` and `datetime_as_string`: every
line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
c=np.busdaycalendar();; (c.weekmask,c.holidays)
c=np.busdaycalendar('1111000');; c.weekmask
c=np.busdaycalendar([1,1,1,1,1,0,1]);; c.weekmask
c=np.busdaycalendar('Mon Tue');; c.weekmask
c=np.busdaycalendar('MonTue Sun');; c.weekmask
c=np.busdaycalendar('SatSun');; c.weekmask
c=np.busdaycalendar(b'SatSun');; c.weekmask
c=np.busdaycalendar(weekmask='1111100',holidays=['2011-07-04','2011-07-01','2011-07-03','2011-07-04','NaT']);; c.holidays
c=np.busdaycalendar(holidays=[]);; c.holidays
c=np.busdaycalendar(holidays='2011-07-04');; c.holidays
c=np.busdaycalendar(holidays=np.array(['2011-07-04','2011-07-01'],'M8[s]'));; c.holidays
np.busdaycalendar('0000000')
np.busdaycalendar('111')
np.busdaycalendar('Mon Tu')
np.busdaycalendar('')
np.busdaycalendar([1,1])
np.busdaycalendar([1,1,1,1,1,0,2])
np.busdaycalendar([1,1,1,1,1,0,'a'])
np.busdaycalendar(5)
np.busdaycalendar(np.array([1,1,1,1,1,0,0])).weekmask
np.busdaycalendar(np.array([[1,1,1,1,1,0,0]]))
np.busdaycalendar(holidays=5)
np.busdaycalendar(holidays=['a'])
np.busdaycalendar(holidays=[['2011-07-04']])
np.busdaycalendar(None)
np.busdaycalendar('1111100',None)
np.busdaycalendar(x=1)
np.busdaycalendar(1,2,3)
c=np.busdaycalendar();; c.weekmask=1
c=np.busdaycalendar();; c.x=1
c=np.busdaycalendar();; c.__init__('1000000');; c.weekmask
np.busdaycalendar.__mro__,np.busdaycalendar.__name__,np.busdaycalendar.__module__
class A(np.busdaycalendar): pass
c=np.busdaycalendar(holidays=['2011-07-04']);; c.holidays[0]='2011-07-05';; c.holidays
""")
def test_calendar(line, late):
    same_line(line, late)


@lines(r"""
mu.busday_offset('2011-10',0,roll='forward')
mu.busday_offset('2011-10',0)
mu.busday_offset('2011-10',[0,1,2],'forward')
mu.busday_offset('2011-10-03',[[0],[1]])
mu.busday_offset(['2011-10-03','2011-10-04'],[1,2,3])
mu.busday_offset('2012-03',0,roll='backward')
mu.busday_offset('2012-03-03',0,roll='modifiedfollowing')
mu.busday_offset('2012-03-03',0,roll='modifiedpreceding')
mu.busday_offset('2012-03-03',0,roll='following')
mu.busday_offset('2012-03-03',0,roll='preceding')
mu.busday_offset('2012-03-03',0,roll='nat')
mu.busday_offset('2012-03-03',0,roll='raise')
mu.busday_offset('2012-03-03',0,roll=b'nat')
mu.busday_offset('2012-03-03',0,roll='n')
mu.busday_offset('2012-03-03',0,roll='other')
mu.busday_offset('2012-03-03',0,roll='')
mu.busday_offset('2012-03-03',0,roll=5)
mu.busday_offset('2012-03-03',0,roll=None)
mu.busday_offset('NaT',0)
mu.busday_offset('NaT',0,roll='nat')
mu.busday_offset('2012-03-02',1.5)
mu.busday_offset('2012-03-02',np.array([1.5]))
mu.busday_offset('2012-03-02',True)
mu.busday_offset('2012-03-02',np.array(2,'m8[D]'))
mu.busday_offset('2012-03-02',np.array(2,'m8[s]'))
mu.busday_offset(['2012-03-02'],['a'])
mu.busday_offset(np.array('2012-03-02T10','M8[h]'),1)
mu.busday_offset(np.array('2012-03','M8[M]'),1)
mu.busday_offset(5,1)
mu.busday_offset('x',1)
mu.busday_offset('2012-03-02',1,weekmask='1111111')
mu.busday_offset('2012-03-02',1,weekmask='0000000')
mu.busday_offset('2012-03-02',1,weekmask=[1]*7,holidays=['2012-03-03'])
mu.busday_offset('2012-03-02',1,busdaycal=np.busdaycalendar('1111111'))
mu.busday_offset('2012-03-02',1,'1111111',busdaycal=np.busdaycalendar('1111111'))
mu.busday_offset('2012-03-02',1,weekmask='1111111',busdaycal=np.busdaycalendar('1111111'))
mu.busday_offset('2012-03-02',1,holidays=[],busdaycal=np.busdaycalendar('1111111'))
mu.busday_offset('2012-03-02',1,busdaycal=5)
mu.busday_offset('2012-03-02',1,busdaycal=None)
o=np.zeros(2,'M8[D]');; mu.busday_offset(['2012-03-02','2012-03-05'],1,out=o) is o
o=np.zeros(2,'M8[D]');; mu.busday_offset(['2012-03-02','2012-03-05'],1,out=o);; o
o=np.zeros(2,'M8[s]');; mu.busday_offset(['2012-03-02','2012-03-05'],1,out=o);; o
o=np.zeros(3,'M8[D]');; mu.busday_offset(['2012-03-02','2012-03-05'],1,out=o);; o
o=np.zeros(2,'i4');; mu.busday_offset(['2012-03-02','2012-03-05'],1,out=o);; o
mu.busday_offset('2012-03-02',1,out=None)
mu.busday_offset('2012-03-02',1,out=5)
mu.busday_offset('2012-03-02')
mu.busday_offset([],[])
mu.busday_offset(dates='2012-03-02',offsets=-3)
import datetime;; mu.busday_offset(datetime.date(2012,3,2),1)
mu.busday_count('2011-01','2011-02')
mu.busday_count('2011','2012')
mu.busday_count('2011','2012',weekmask='Sat')
mu.busday_count(['2011-01','2011-03'],['2011-02','2011-02'])
mu.busday_count(['2011-01','2011-03'],['2011-02','2011-02','2011-03'])
mu.busday_count('2011-01','NaT')
mu.busday_count('2011-01',5)
mu.busday_count('2011-01','2011-02',busdaycal=np.busdaycalendar('1111111'))
mu.busday_count('2011-01','2011-02','1111111',busdaycal=np.busdaycalendar('1111111'))
mu.busday_count('2011-01','2011-02',holidays=['2011-01-03'])
o=np.zeros(2,'i4');; mu.busday_count(['2011-01','2011-03'],'2011-02',out=o);; o
o=np.zeros(2,'i8');; mu.busday_count(['2011-01','2011-03'],'2011-02',out=o) is o
o=np.zeros(2,'?');; mu.busday_count(['2011-01','2011-03'],'2011-02',out=o)
mu.busday_count('2011-01','2011-02',out=None)
mu.busday_count(begindates='2011-01',enddates='2011-02')
mu.busday_count('2011-01')
mu.is_busday(['2011-07-01','2011-07-02','2011-07-18'],holidays=['2011-07-01','2011-07-04','2011-07-17'])
mu.is_busday('2011-07-01')
mu.is_busday('NaT')
mu.is_busday('2011-07-02','1111111')
mu.is_busday('2011-07-02',busdaycal=np.busdaycalendar('1111111'))
mu.is_busday('2011-07-02','1111111',busdaycal=np.busdaycalendar('1111111'))
mu.is_busday(5)
mu.is_busday(['2011-07-01T10'])
o=np.zeros(1,'?');; mu.is_busday(['2011-07-01'],out=o);; o
o=np.zeros(1,'i4');; mu.is_busday(['2011-07-01'],out=o);; o
mu.is_busday('2011-07-01',out=5)
mu.is_busday()
class A(np.ndarray): __array_priority__=5.\nd=np.array(['2011-03-01','2011-03-02'],'M8[D]')\na=d.view(A);; [type(x).__name__ for x in (mu.busday_offset(a,1),mu.busday_offset(d,np.array([1,2]).view(A)),mu.busday_count(d,a),mu.is_busday(a),mu.is_busday(a[0]))]
""")
def test_business_days(line, late):
    same_line(line, late)


@lines(r"""
mu.datetime_data(np.dtype('M8[s]'))
mu.datetime_data('M8[25us]')
mu.datetime_data('m8')
mu.datetime_data('i4')
mu.datetime_data('nothing')
mu.datetime_data()
mu.datetime_data(np.dtype('m8[7D]').type)
mu.datetime_as_string(np.array('2002-10-27T04:30','M8[m]'))
mu.datetime_as_string(np.array(['2002-10-27T04:30','NaT'],'M8[m]'))
mu.datetime_as_string(np.array(['2002-10-27T04:30','NaT'],'M8[m]'),timezone='UTC')
mu.datetime_as_string(np.array(['2002-10-27T04:30','NaT'],'M8[m]'),timezone='local')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),timezone='naive')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),timezone=b'UTC')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),timezone='x')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),timezone=5)
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),timezone=None)
import datetime as d;; mu.datetime_as_string(np.array(['2002-10-27T04:30','1960-01-01'],'M8[m]'),timezone=d.timezone(d.timedelta(hours=5,minutes=30)))
import datetime as d;; mu.datetime_as_string(np.array(['2002-10-27T04:30','1960-01-01'],'M8[m]'),timezone=d.timezone(d.timedelta(hours=-3)))
import datetime as d;; mu.datetime_as_string(np.array(['0000-10-27T04:30'],'M8[m]'),timezone=d.timezone.utc)
import datetime as d;; mu.datetime_as_string(np.array(['12002-10-27T04:30'],'M8[m]'),timezone=d.timezone.utc)
import zoneinfo;; mu.datetime_as_string(np.array(['2002-07-27T04:30','2002-12-27T04:30'],'M8[m]'),timezone=zoneinfo.ZoneInfo('US/Eastern'))
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),unit='h')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),unit='h',casting='unsafe')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),unit='h',casting='safe')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),unit='Y')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),'s')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),b's')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),'nothing')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),'')
mu.datetime_as_string(np.array(['2002-10-27T04:30'],'M8[m]'),5)
mu.datetime_as_string(np.array(['2002-10-27T04:30','2002-10-27T00:00'],'M8[us]'),'auto')
mu.datetime_as_string(np.array('2002-10-27T04:30:12.123400','M8[us]'),'auto')
mu.datetime_as_string(np.array([['2002'],['2003']],'M8[Y]'))
mu.datetime_as_string(np.array([['2002'],['2003']],'M8[Y]'),'D','UTC')
mu.datetime_as_string(np.array(['2002'],'M8[Y]'),'W')
mu.datetime_as_string(np.array(5))
mu.datetime_as_string('2002-10')
mu.datetime_as_string(np.array([],'M8[s]'))
mu.datetime_as_string()
mu.datetime_as_string(arr=np.array(5,'M8[s]'),x=5)
mu.datetime_as_string(np.array([1,2],'>M8[s]'))
mu.datetime_as_string(np.array(5,'M8'))
mu.datetime_as_string(np.array(['1','2'],'M8[s]')[::-1])
""")
def test_datetime_strings(line, late):
    same_line(line, late)
