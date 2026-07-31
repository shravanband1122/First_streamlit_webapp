# import libraries
import streamlit as st
import pandas
import numpy 
import sklearn.linear_model
import matplotlib.pyplot as plt
# add Title
st.title("Make Prediction Web App")

#add a instruction
st.text("Please upload yourfile in sidebar")

# display the side bar
st.sidebar.text("Upload your file here")

# add uploader file
uploadfile=st.sidebar.file_uploader("Upload Your excel file only", type=[".xlsx"])

# user input
usertopredict = st.sidebar.number_input("Tempreature to predict")


# start analysis button
startanalysis = st.sidebar.button("Start Analysis")

# if start analysis
if startanalysis:
    ### paste the code we develop in notebook or write again
    dataset = pandas.read_excel(uploadfile)
    print(dataset)

    # user message
    st.text("Here is the discription of dataset")
    # add general describtion
    st.write(dataset.describe())

    # add a user message 
    st.info(" Here is a plot to see distributions and correlations")
    #display scatter code
    from pandas.plotting import scatter_matrix

    # display the scatter matrix
    scatter_matrix(dataset, diagonal="hist", figsize=(8, 8))

    # display the plot 
    st.pyplot()

    # get x and y
    # x = dataset.iloc[:, [0, 1, 2, 3]].values
    x = dataset.loc[:, ["Temperature"]]
    # x = dataset.iloc[:, [0]].values

    # y = dataset.iloc[:, -1].values
    y = dataset.loc[:, ["Power Electric"]]

    # create object model
    regressor = sklearn.linear_model.LinearRegression()

    # train model
    regressor.fit(x, y)

    # naive test
    print("Model fit is ok")
    import numpy 
    # data to predict
    xPredict = numpy.array([[
    usertopredict
    # temperature
    #19,
    # volume
    # 54,
    # pressure
    # 1013,
    # humidity
    # 73,
    ]])
    # do predictions
    prediction = regressor.predict(xPredict)[0]

    st.success("With temperature " + str(xPredict[0]) + ": " + str(prediction))

    # display the figure
    # user message
    st.info("here you can see your data (blue), the model (red line) and Prediction(yellow line)")
    # create figure
    fig, ax = plt.subplots()
    # add labels to plots
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Power Electric")

    # dataset
    ax.scatter(x, y)

    # plotting the line
    ax.plot(x, regressor.intercept_[0] + regressor.coef_[0] * x, c="r")

    # plot prediction
    ax.scatter(xPredict, prediction, c="y", linewidth=12)

    st.pyplot(fig)



